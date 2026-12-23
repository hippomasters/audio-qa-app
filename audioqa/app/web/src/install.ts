import { useSyncExternalStore } from "react";

interface InstallPrompt extends Event {
  prompt(): Promise<unknown>;
}

let offer: InstallPrompt | null = null;
const listeners = new Set<() => void>();

function setOffer(next: InstallPrompt | null) {
  offer = next;
  for (const listener of listeners) listener();
}

export function prepareInstall() {
  window.addEventListener("beforeinstallprompt", (e) => {
    e.preventDefault();
    setOffer(e as InstallPrompt);
  });
  window.addEventListener("appinstalled", () => setOffer(null));
  if (import.meta.env.PROD && "serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => undefined);
}

export async function install() {
  const current = offer;
  setOffer(null);
  await current?.prompt();
}

const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => listeners.delete(listener);
};

export const useCanInstall = () => useSyncExternalStore(subscribe, () => offer !== null);
