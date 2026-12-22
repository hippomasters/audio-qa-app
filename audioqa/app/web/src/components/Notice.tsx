import { X } from "lucide-react";
import { useEffect } from "react";

const VISIBLE_MS = 8000;

export function Notice({ message, onClose }: { message: string; onClose: () => void }) {
  useEffect(() => {
    const timer = setTimeout(onClose, VISIBLE_MS);
    return () => clearTimeout(timer);
  }, [message, onClose]);
  return (
    <div className="notice" role="alert">
      <span>{message}</span>
      <button className="icon-button" aria-label="Close message" onClick={onClose}>
        <X className="icon" />
      </button>
    </div>
  );
}
