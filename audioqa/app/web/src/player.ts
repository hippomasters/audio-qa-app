import { useSyncExternalStore } from "react";

export interface PlayerState {
  recordingId: string | null;
  playing: boolean;
  time: number;
  rate: number;
  error: boolean;
}

/** One audio element for the whole page: only one recording plays at a time. */
class Player {
  private audio = new Audio();
  private listeners = new Set<() => void>();
  private state: PlayerState = { recordingId: null, playing: false, time: 0, rate: 1, error: false };

  constructor() {
    this.audio.preload = "metadata";
    const read = () => this.set({ time: this.audio.currentTime, playing: !this.audio.paused });
    for (const event of ["timeupdate", "play", "pause", "seeked", "ended"]) this.audio.addEventListener(event, read);
    this.audio.addEventListener("error", () => this.set({ playing: false, error: this.state.recordingId !== null }));
  }

  private set(change: Partial<PlayerState>) {
    this.state = { ...this.state, ...change };
    for (const listener of this.listeners) listener();
  }

  private open(recordingId: string) {
    if (this.state.recordingId === recordingId && !this.state.error) return;
    this.audio.src = `/api/recordings/${recordingId}/audio`;
    this.audio.playbackRate = this.state.rate;
    this.audio.defaultPlaybackRate = this.state.rate;
    this.set({ recordingId, time: 0, playing: false, error: false });
  }

  playFrom(recordingId: string, time: number) {
    this.open(recordingId);
    this.audio.currentTime = time;
    this.set({ time });
    this.resume();
  }

  seek(recordingId: string, time: number) {
    this.open(recordingId);
    this.audio.currentTime = Math.max(0, time);
    this.set({ time: Math.max(0, time) });
  }

  toggle(recordingId: string) {
    this.open(recordingId);
    if (this.audio.paused) this.resume();
    else this.audio.pause();
  }

  private resume() {
    // The promise rejects when another action interrupts the start; the error event reports real failures.
    this.audio.play().catch(() => this.set({ playing: !this.audio.paused }));
  }

  pause() {
    this.audio.pause();
  }

  close(recordingId: string) {
    if (this.state.recordingId !== recordingId) return;
    this.audio.pause();
    this.set({ recordingId: null, playing: false, time: 0, error: false });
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

export const usePlayer = () => useSyncExternalStore(player.subscribe, player.snapshot);
