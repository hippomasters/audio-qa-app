import { type ReactNode, useId, useRef } from "react";

interface Props {
  label: ReactNode;
  name: string;
  className?: string;
  align?: "start" | "end";
  children: ReactNode;
}

/** A button that opens a panel. Escape, a click outside, or a choice in the menu closes the panel. */
export function Popover({ label, name, className = "button", align = "start", children }: Props) {
  const id = useId();
  const button = useRef<HTMLButtonElement>(null);
  const panel = useRef<HTMLDivElement>(null);

  function place() {
    if (!button.current || !panel.current) return;
    const b = button.current.getBoundingClientRect();
    const p = panel.current;
    const below = window.innerHeight - b.bottom;
    p.style.maxHeight = `${Math.max(below, b.top) - 24}px`;
    const left = align === "start" ? b.left : b.right - p.offsetWidth;
    p.style.left = `${Math.max(12, Math.min(left, window.innerWidth - p.offsetWidth - 12))}px`;
    if (below > b.top) {
      p.style.top = `${b.bottom + 8}px`;
      p.style.bottom = "auto";
    } else {
      p.style.top = "auto";
      p.style.bottom = `${window.innerHeight - b.top + 8}px`;
    }
  }

  return (
    <>
      <button ref={button} type="button" className={className} popoverTarget={id} aria-label={typeof label === "string" ? undefined : name}>
        {label}
      </button>
      <div
        ref={panel}
        id={id}
        popover="auto"
        className="popover"
        role="dialog"
        aria-label={name}
        onClick={(e) => {
          if ((e.target as Element).closest("button.menu-item")) e.currentTarget.hidePopover();
        }}
        onToggle={(e) => {
          if (e.newState === "open") place();
        }}
      >
        {children}
      </div>
    </>
  );
}
