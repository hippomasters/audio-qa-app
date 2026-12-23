import { useEffect, useRef } from "react";

const TYPING = "input, textarea, select, [contenteditable]";
const PRESSABLE = "button, a, [role=button], [role=slider]";

function nameOf(e: KeyboardEvent): string {
  const key = e.key.toLowerCase();
  return e.ctrlKey || e.metaKey ? `ctrl+${key}` : key;
}

export function useShortcuts(active: boolean, actions: Record<string, () => void>) {
  const latest = useRef(actions);
  useEffect(() => {
    latest.current = actions;
  });
  useEffect(() => {
    if (!active) return;
    function onKey(e: KeyboardEvent) {
      const name = nameOf(e);
      const action = latest.current[name];
      const target = e.target as Element;
      if (!action || e.altKey || e.repeat || e.defaultPrevented) return;
      if (document.querySelector("dialog[open], [popover]:popover-open")) return;
      const typing = target.matches(TYPING);
      if (typing && name !== "escape" && !name.startsWith("ctrl+")) return;
      if (name === " " && target.closest(PRESSABLE)) return;
      e.preventDefault();
      action();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [active]);
}
