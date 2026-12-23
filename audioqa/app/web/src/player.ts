import { useSyncExternalStore } from "react";

export interface Piece {
  recordingId: string;
  start: number;
  end: number;
}

export interface PlayerState {
  owner: string | null;
  recordingId: string | null;
  playing: boolean;
  time: number;
  rate: number;
  failed: string | null;
}

class Player {
  private audio = new Audio();
  private listeners = new Set<() => void>();
  private queue: Piece[] = [];
  private frame = 0;
  private context: AudioContext | null = null;
  private meter: AnalyserNode | null = null;
  private samples = new Uint8Array(512);
  private state: PlayerState = { owner: null, recordingId: null, playing: false, time: 0, rate: 1, failed: null };

  constructor() {
    this.audio.preload = "metadata";
    for (const event of ["timeupdate", "seeked"]) this.audio.addEventListener(event, this.read);
    this.audio.addEventListener("ended", () => this.next());
    this.audio.addEventListener("pause", () => {
      if (!this.audio.ended) this.set({ playing: false });
    });
    this.audio.addEventListener("playing", () => {
      this.set({ playing: true });
      this.follow();
    });
    this.audio.addEventListener("error", () => {
      if (this.audio.hasAttribute("src")) this.set({ playing: false, owner: null, failed: this.state.recordingId });
    });
  }

  private set(change: Partial<PlayerState>) {
    this.state = { ...this.state, ...change };
    for (const listener of this.listeners) listener();
  }

  private read = () => {
    const [piece] = this.queue;
    if (this.audio.seeking || this.audio.ended) return;
    if (piece && this.state.playing && this.audio.currentTime >= piece.end) this.next();
    else if (this.audio.currentTime !== this.state.time) this.set({ time: this.audio.currentTime });
  };

  private follow = () => {
    cancelAnimationFrame(this.frame);
    if (this.audio.paused) return;
    this.read();
    this.frame = requestAnimationFrame(this.follow);
  };

  private open(recordingId: string) {
    if (this.state.recordingId === recordingId && this.state.failed === null) return;
    this.audio.src = `/api/recordings/${recordingId}/audio`;
    this.audio.defaultPlaybackRate = this.state.rate;
    this.audio.playbackRate = this.state.rate;
    this.set({ recordingId, failed: null });
  }

  private listen() {
    if (!this.context && "AudioContext" in window) {
      this.context = new AudioContext();
      this.meter = this.context.createAnalyser();
      this.meter.fftSize = this.samples.length;
      this.context.createMediaElementSource(this.audio).connect(this.meter);
      this.meter.connect(this.context.destination);
    }
    if (this.context?.state === "suspended") void this.context.resume();
  }

  level(): number {
    if (!this.meter) return 0;
    this.meter.getByteTimeDomainData(this.samples);
    const power = this.samples.reduce((sum, v) => sum + (v - 128) ** 2, 0) / this.samples.length;
    return Math.min(1, Math.sqrt(power) / 20);
  }

  private resume() {
    this.listen();
    this.set({ playing: true });
    this.audio.play().catch(() => this.set({ playing: !this.audio.paused }));
  }

  private startFirst() {
    const [piece] = this.queue;
    if (!piece) return;
    this.open(piece.recordingId);
    this.audio.currentTime = piece.start;
    this.set({ time: piece.start });
    this.resume();
  }

  private next() {
    this.queue.shift();
    if (this.queue.length > 0) this.startFirst();
    else this.stop();
  }

  play(owner: string, pieces: Piece[]) {
    if (pieces.length === 0) return;
    this.queue = [...pieces];
    this.set({ owner });
    this.startFirst();
  }

  toggle(owner: string, pieces: Piece[]) {
    if (this.state.owner === owner && this.state.playing) this.stop();
    else this.play(owner, pieces);
  }

  stop() {
    this.queue = [];
    this.audio.pause();
    this.set({ owner: null, playing: false });
  }

  pauseOrResume(): boolean {
    if (this.state.owner === null) return false;
    if (this.state.playing) this.audio.pause();
    else this.resume();
    return true;
  }

  seek(recordingId: string, time: number) {
    const [piece] = this.queue;
    if (this.state.owner === null || this.state.recordingId !== recordingId || (piece && piece.end !== Infinity)) this.stop();
    this.open(recordingId);
    this.audio.currentTime = Math.max(0, time);
    this.set({ time: Math.max(0, time) });
  }

  close(recordingId: string) {
    if (this.state.recordingId !== recordingId) return;
    this.stop();
    this.set({ recordingId: null, time: 0, failed: null });
    this.audio.removeAttribute("src");
    this.audio.load();
  }

  setRate(rate: number) {
    this.audio.playbackRate = rate;
    this.audio.defaultPlaybackRate = rate;
    this.set({ rate });
  }

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  snapshot = () => this.state;
}

export const player = new Player();

export function usePlayer<T extends string | number | boolean | null>(select: (state: PlayerState) => T): T {
  return useSyncExternalStore(player.subscribe, () => select(player.snapshot()));
}
