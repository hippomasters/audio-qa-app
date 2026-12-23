import { type ReactNode, type RefObject, useEffect, useId, useRef } from "react";

interface Props {
  title: string;
  onClose: () => void;
  children: (close: () => void) => ReactNode;
}

export function Dialog({ title, onClose, children }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const id = useId();
  useEffect(() => dialog.current?.showModal(), []);
  return (
    <dialog ref={dialog} className="dialog" onClose={onClose} aria-labelledby={id}>
      <h2 id={id}>{title}</h2>
      <Content dialog={dialog}>{children}</Content>
    </dialog>
  );
}

function Content({ dialog, children }: { dialog: RefObject<HTMLDialogElement | null>; children: Props["children"] }) {
  return children(() => dialog.current?.close());
}
