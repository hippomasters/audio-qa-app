import { api, type Setup } from "../api";
import { bytes } from "../format";

export function UnsupportedScreen({ message }: { message: string }) {
  return (
    <main className="screen">
      <h1>Audio Q&amp;A cannot run on this computer</h1>
      <p className="lead">{message}</p>
    </main>
  );
}

export function ProblemScreen({ message }: { message: string }) {
  return (
    <main className="screen">
      <h1>Audio Q&amp;A cannot open your library</h1>
      <p className="lead" role="alert">
        {message}
      </p>
    </main>
  );
}

export function StoppedScreen({ unexpected = false }: { unexpected?: boolean }) {
  return (
    <main className="screen">
      <h1>{unexpected ? "Audio Q&A does not respond" : "Audio Q&A is closed"}</h1>
      <p className="lead">
        {unexpected
          ? "Open it again from the applications menu."
          : "You can close this page. To start again, open Audio Q&A from the applications menu."}
      </p>
    </main>
  );
}

export function SetupScreen({ setup, notice, onError }: { setup: Setup; notice: string | null; onError: (e: unknown) => void }) {
  if (setup.status === "checking") return <main className="screen" aria-busy="true" />;
  const running = setup.status === "running";
  const total = setup.items.reduce((sum, i) => sum + i.size, 0);
  const done = setup.items.reduce((sum, i) => sum + i.done, 0);
  return (
    <main className="screen">
      <h1>One download before you start</h1>
      <p className="lead">
        Audio Q&amp;A runs its models on this computer, so your recordings never leave it. The models are {bytes(total)}. You can close this
        page while they download.
      </p>
      <ul className="downloads">
        {setup.items.map((i) => (
          <li key={i.id}>
            <span>{i.label}</span>
            <span className="meta time">
              {i.done > 0 && i.done < i.size ? `${bytes(i.done)} of ${bytes(i.size)}` : i.done > 0 ? "Ready" : bytes(i.size)}
            </span>
            <div
              className="bar"
              role="progressbar"
              aria-label={`Download of ${i.label}`}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={i.size ? Math.round((i.done / i.size) * 100) : 0}
            >
              <div style={{ transform: `scaleX(${i.size ? i.done / i.size : 0})` }} />
            </div>
          </li>
        ))}
      </ul>
      {(setup.error ?? notice) && (
        <p className="error" role="alert">
          {setup.error ?? notice}
        </p>
      )}
      <div className="row">
        {running ? (
          <button className="button" onClick={() => void api.cancelSetup().catch(onError)}>
            Pause
          </button>
        ) : (
          <button className="button primary" onClick={() => void api.startSetup().catch(onError)}>
            {done > 0 || setup.error ? "Continue the download" : `Download ${bytes(total)}`}
          </button>
        )}
      </div>
    </main>
  );
}
