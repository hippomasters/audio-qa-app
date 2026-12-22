import { useCallback, useSyncExternalStore } from "react";

const read = () => window.location.hash.match(/^#\/recording\/([0-9a-f]{16})$/)?.[1] ?? null;

const subscribe = (listener: () => void) => {
  window.addEventListener("hashchange", listener);
  return () => window.removeEventListener("hashchange", listener);
};

/** Put the recording that is shown into the address without a new entry in the browser history. */
export function pinSelection(id: string) {
  if (id === read()) return;
  window.history.replaceState(null, "", `#/recording/${id}`);
  window.dispatchEvent(new HashChangeEvent("hashchange"));
}

/** The selected recording is a part of the address, so that reload and the back button work. */
export function useSelection() {
  const selected = useSyncExternalStore(subscribe, read);
  const select = useCallback((next: string | ((current: string | null) => string)) => {
    const id = typeof next === "string" ? next : next(read());
    if (id !== read()) window.location.hash = `/recording/${id}`;
  }, []);
  return [selected, select] as const;
}
