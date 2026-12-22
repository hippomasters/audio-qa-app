import { useCallback, useSyncExternalStore } from "react";

const read = () => window.location.hash.match(/^#\/recording\/([0-9a-f]{16})$/)?.[1] ?? null;

const subscribe = (listener: () => void) => {
  window.addEventListener("hashchange", listener);
  return () => window.removeEventListener("hashchange", listener);
};

export function pinSelection(id: string) {
  if (id === read()) return;
  window.history.replaceState(null, "", `#/recording/${id}`);
  window.dispatchEvent(new HashChangeEvent("hashchange"));
}

export function useSelection() {
  const selected = useSyncExternalStore(subscribe, read);
  const select = useCallback((next: string | ((current: string | null) => string)) => {
    const id = typeof next === "string" ? next : next(read());
    if (id !== read()) window.location.hash = `/recording/${id}`;
  }, []);
  return [selected, select] as const;
}
