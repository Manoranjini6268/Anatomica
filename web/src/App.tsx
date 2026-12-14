import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api, type ModelEntry } from "./api";
import Workspace from "./pages/Workspace";
import TokenLens from "./pages/TokenLens";
import Attention from "./pages/Attention";
import InterventionLab from "./pages/InterventionLab";
import Circuits from "./pages/Circuits";
import Suites from "./pages/Suites";
import Compare from "./pages/Compare";
import SettingsPage from "./pages/Settings";

const ROUTES = [
  { id: "workspace", label: "Workspace", el: Workspace },
  { id: "lens", label: "Token lens", el: TokenLens },
  { id: "attention", label: "Attention", el: Attention },
  { id: "lab", label: "Intervention lab", el: InterventionLab },
  { id: "circuits", label: "Circuits", el: Circuits },
  { id: "suites", label: "Suites", el: Suites },
  { id: "compare", label: "Compare", el: Compare },
  { id: "settings", label: "Settings", el: SettingsPage },
] as const;

interface SystemInfo {
  ram: { total_mb?: number; available_mb?: number };
  worker: {
    worker_rss_mb: number | null;
    loaded: { model: string; device: string }[];
    busy?: boolean;
    running_job?: { kind: string; progress: { done: number; total: number } | null };
  };
  devices: string[];
}

interface AppState {
  models: ModelEntry[];
  model: string;
  setModel: (m: string) => void;
  refresh: () => void;
  navigate: (route: string, params?: Record<string, string>) => void;
  params: URLSearchParams;
}

const Ctx = createContext<AppState | null>(null);
export const useApp = () => useContext(Ctx)!;

function parseHash(): [string, URLSearchParams] {
  const h = window.location.hash.replace(/^#\/?/, "");
  const [route, query] = h.split("?");
  return [route || "workspace", new URLSearchParams(query ?? "")];
}

export default function App() {
  const [[route, params], setRoute] = useState(parseHash);
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [model, setModelState] = useState(() => localStorage.getItem("anatomica.model") ?? "gpt2-small");
  const [system, setSystem] = useState<SystemInfo | null>(null);
  const [offline, setOffline] = useState(false);

  const refresh = useCallback(() => {
    api.get<{ models: ModelEntry[] }>("/models")
      .then((r) => {
        setModels(r.models);
        setOffline(false);
      })
      .catch(() => setOffline(true));
    api.get<SystemInfo>("/system").then(setSystem).catch(() => undefined);
  }, []);

  useEffect(() => {
    refresh();
    const t = setInterval(() => api.get<SystemInfo>("/system").then(setSystem).catch(() => setOffline(true)), 10000);
    const onHash = () => setRoute(parseHash());
    window.addEventListener("hashchange", onHash);
    return () => {
      clearInterval(t);
      window.removeEventListener("hashchange", onHash);
    };
  }, [refresh]);

  const setModel = (m: string) => {
    localStorage.setItem("anatomica.model", m);
    setModelState(m);
  };
  const navigate = (r: string, p?: Record<string, string>) => {
    window.location.hash = `/${r}${p ? "?" + new URLSearchParams(p).toString() : ""}`;
  };

  const Page = (ROUTES.find((r) => r.id === route) ?? ROUTES[0]).el;
  const loaded = system?.worker.loaded[0];

  return (
    <Ctx.Provider value={{ models, model, setModel, refresh, navigate, params }}>
      <div className="app">
        <nav className="side" aria-label="Main">
          <div className="brand">
            ANATOMICA
            <small>transformer inspection workbench</small>
          </div>
          {ROUTES.map((r) => (
            <a key={r.id} href={`#/${r.id}`} aria-current={route === r.id ? "page" : undefined}>
              {r.label}
            </a>
          ))}
          <div className="spacer" />
          <div className="status mono" aria-live="polite">
            {offline ? (
              <span className="bad">API offline — run `anatomica serve`</span>
            ) : (
              <>
                <div>model: {loaded ? `${loaded.model} (${loaded.device})` : "none loaded"}</div>
                {system?.worker.busy && (
                  <div className="warn">
                    worker busy: {system.worker.running_job?.kind}
                    {system.worker.running_job?.progress ? ` ${system.worker.running_job.progress.done}/${system.worker.running_job.progress.total}` : ""}
                  </div>
                )}
                <div>
                  worker RSS: {system?.worker.worker_rss_mb != null ? `${Math.round(system.worker.worker_rss_mb)} MB` : "n/a"}
                </div>
                <div>
                  RAM free: {system?.ram.available_mb != null ? `${(system.ram.available_mb / 1024).toFixed(1)} / ${((system.ram.total_mb ?? 0) / 1024).toFixed(1)} GB` : "n/a"}
                </div>
                <div>devices: {system?.devices.join(", ") ?? "n/a"}</div>
              </>
            )}
          </div>
        </nav>
        <main>
          <Page />
        </main>
      </div>
    </Ctx.Provider>
  );
}

export function ModelPicker() {
  const { models, model, setModel } = useApp();
  return (
    <label>
      Model
      <select value={model} onChange={(e) => setModel(e.target.value)}>
        {models.map((m) => (
          <option key={m.id} value={m.id}>
            {m.id}
            {m.status !== "verified" ? ` (${m.status})` : ""}
          </option>
        ))}
        {!models.length && <option value={model}>{model}</option>}
      </select>
    </label>
  );
}
