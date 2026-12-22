import { type QueryClient, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import type { AppState, Progress, ServerEvent } from "./api";

export type LiveProgress = Progress & { receivedAt: number };
export type Connection = "connecting" | "open" | "lost" | "closed";
export type Added = Extract<ServerEvent, { type: "added" }>;

function refresh(client: QueryClient, event: ServerEvent) {
  switch (event.type) {
    case "hello":
      void client.invalidateQueries();
      break;
    case "library":
      void client.invalidateQueries({ queryKey: ["library"] });
      void client.invalidateQueries({ queryKey: ["questions"] });
      break;
    case "questions":
    case "recording":
      void client.invalidateQueries({ queryKey: [event.type, event.recording_id] });
      break;
    case "setup":
      client.setQueryData<AppState>(["state"], (old) => old && { ...old, setup: event.setup });
      break;
    case "problem":
      client.setQueryData<AppState>(["state"], (old) => old && { ...old, problem: event.problem });
      if (event.problem === null) void client.invalidateQueries(); // requests may have failed in the meantime
      break;
  }
}

/** Follow the events of the server and keep all queries up to date. */
export function useLive(onAdded: (event: Added) => void) {
  const client = useQueryClient();
  const [connection, setConnection] = useState<Connection>("connecting");
  const [progress, setProgress] = useState<LiveProgress | null>(null);

  useEffect(() => {
    const source = new EventSource("/api/events");
    source.onmessage = (message: MessageEvent<string>) => {
      const event = JSON.parse(message.data) as ServerEvent;
      if (event.type === "hello") setConnection("open");
      if (event.type === "closed") {
        setConnection("closed");
        source.close();
        return;
      }
      if (event.type === "progress") setProgress({ ...event, receivedAt: Date.now() });
      if (event.type === "added") onAdded(event);
      refresh(client, event);
    };
    source.onerror = () => setConnection((c) => (c === "closed" ? c : "lost"));
    return () => source.close();
  }, [client, onAdded]);

  return { connection, progress };
}
