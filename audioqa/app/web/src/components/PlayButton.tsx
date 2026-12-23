import { Play, Square } from "lucide-react";
import type { ReactNode } from "react";
import { type Piece, player, usePlayer } from "../player";

interface Props {
  owner: string;
  pieces: () => Piece[];
  className?: string;
  label?: string;
  children?: ReactNode;
}

export function PlayButton({ owner, pieces, className = "button", label, children }: Props) {
  const playing = usePlayer((s) => s.playing && s.owner === owner);
  return (
    <button
      type="button"
      className={playing ? `${className} playing` : className}
      aria-label={label && (playing ? "Stop" : label)}
      onClick={() => player.toggle(owner, pieces())}
    >
      {playing ? <Square className="icon solid" /> : <Play className="icon solid" />}
      {children && <span>{playing ? "Stop" : children}</span>}
    </button>
  );
}
