import { useQueryClient } from "@tanstack/react-query";
import { api, type AppState } from "../api";
import { install, useCanInstall } from "../install";
import { player, usePlayer } from "../player";
import { setTheme, type Theme, useTheme } from "../settings";
import { Dialog } from "./Dialog";

const THEMES: [Theme, string][] = [
  ["system", "Follow the computer"],
  ["light", "Light"],
  ["dark", "Dark"],
];
export const RATES = [0.75, 1, 1.25, 1.5, 2];
const SHORTCUTS = [
  ["/", "Write a question"],
  ["Space", "Pause or continue the sound"],
  ["T", "Open or close the full transcript"],
  ["N", "Open or close the notes"],
  ["Ctrl + K", "Search all recordings"],
  ["Esc", "Go back to the answers"],
];

interface Props {
  state: AppState;
  onClose: () => void;
  onError: (e: unknown) => void;
}

export function Settings({ state, onClose, onError }: Props) {
  const client = useQueryClient();
  const canInstall = useCanInstall();
  const theme = useTheme();
  const rate = usePlayer((s) => s.rate);
  return (
    <Dialog title="Settings" onClose={onClose}>
      {(close) => (
        <div className="settings">
          <fieldset>
            <legend>Colours</legend>
            <div className="switch">
              {THEMES.map(([value, label]) => (
                <label key={value}>
                  <input type="radio" name="theme" checked={theme === value} onChange={() => setTheme(value)} />
                  <span>{label}</span>
                </label>
              ))}
            </div>
          </fieldset>
          <label className="setting">
            Playback speed
            <select value={rate} onChange={(e) => player.setRate(Number(e.target.value))}>
              {RATES.map((r) => (
                <option key={r} value={r}>
                  {r}×
                </option>
              ))}
            </select>
          </label>
          <label className="setting">
            <span>
              Start with the computer
              <small>Audio Q&amp;A waits in the background and uses no graphics memory until you open it.</small>
            </span>
            <input
              type="checkbox"
              checked={state.autostart}
              onChange={(e) =>
                void api
                  .setAutostart(e.target.checked)
                  .catch(onError)
                  .finally(() => void client.invalidateQueries({ queryKey: ["state"] }))
              }
            />
          </label>
          {canInstall && (
            <div className="setting">
              <span>
                Own window
                <small>Use Audio Q&amp;A like a program, without the browser around it.</small>
              </span>
              <button className="button" onClick={() => void install()}>
                Install
              </button>
            </div>
          )}
          <section aria-labelledby="shortcuts">
            <h3 id="shortcuts">Keyboard</h3>
            <dl className="shortcuts">
              {SHORTCUTS.map(([key, what]) => (
                <div key={key}>
                  <dt>
                    <kbd>{key}</kbd>
                  </dt>
                  <dd>{what}</dd>
                </div>
              ))}
            </dl>
          </section>
          <p className="meta">
            Version {state.version}
            {state.gpu.name && `, ${state.gpu.name}`}. Log files: {state.logs}
          </p>
          <div className="row end">
            <button className="button primary" onClick={close}>
              Done
            </button>
          </div>
        </div>
      )}
    </Dialog>
  );
}
