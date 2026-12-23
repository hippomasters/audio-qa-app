import type { ReactNode } from "react";
import { Dialog } from "./Dialog";

interface Props {
  title: string;
  action: string;
  children: ReactNode;
  onConfirm: () => void;
  onClose: () => void;
}

export function Confirm({ title, action, children, onConfirm, onClose }: Props) {
  return (
    <Dialog title={title} onClose={onClose}>
      {(close) => (
        <>
          <p>{children}</p>
          <div className="row end">
            <button className="button" onClick={close}>
              Cancel
            </button>
            <button
              className="button primary"
              onClick={() => {
                onConfirm();
                close();
              }}
            >
              {action}
            </button>
          </div>
        </>
      )}
    </Dialog>
  );
}
