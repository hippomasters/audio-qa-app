import { useCallback, useRef, useState } from "react";
import { upload } from "./api";
import type { Upload } from "./components/Imports";

/** Files on their way to the server, one after the other. The server lists them as imports when they arrive. */
export function useUploads(onError: (e: unknown) => void) {
  const [uploads, setUploads] = useState<Upload[]>([]);
  const queue = useRef<Promise<void>>(Promise.resolve());

  const add = useCallback(
    (files: File[]) => {
      for (const file of files) {
        const id = crypto.randomUUID();
        setUploads((all) => [...all, { id, name: file.name, fraction: 0 }]);
        const send = async () => {
          try {
            await upload(file, (fraction) => setUploads((all) => all.map((u) => (u.id === id ? { ...u, fraction } : u))));
          } catch (e) {
            onError(e);
          } finally {
            setUploads((all) => all.filter((u) => u.id !== id));
          }
        };
        queue.current = queue.current.then(send);
      }
    },
    [onError],
  );
  return { uploads, add };
}
