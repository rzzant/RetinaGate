import { useEffect, useState } from 'react';
import type { EvidenceBundle } from './lib/types';
import { workerClient } from './lib/workerClient';
import { EvidencePage } from './pages/EvidencePage';
import { HomePage, type PageId } from './pages/HomePage';
import { MethodPage } from './pages/MethodPage';
import { TryItPage } from './pages/TryItPage';

declare global {
  interface Window {
    __RETINAGATE_AUDIT_RESULT__?: unknown;
  }
}

function pageFromLocation(): PageId {
  const hash = window.location.hash.replace(/^#\/?/, '').toLowerCase();
  if (hash === 'try' || hash === 'evidence' || hash === 'method') return hash;
  const path = window.location.pathname.replace(/^\//, '').toLowerCase();
  if (path === 'try' || path === 'evidence' || path === 'method') return path;
  return 'home';
}

export function App() {
  const [page, setPage] = useState<PageId>(pageFromLocation);
  const [bundle, setBundle] = useState<EvidenceBundle | null>(null);
  const [bundleError, setBundleError] = useState<string | null>(null);

  useEffect(() => {
    const onPop = () => setPage(pageFromLocation());
    window.addEventListener('popstate', onPop);
    window.addEventListener('hashchange', onPop);
    return () => {
      window.removeEventListener('popstate', onPop);
      window.removeEventListener('hashchange', onPop);
    };
  }, []);

  useEffect(() => {
    fetch('/data/evidence_bundle.json')
      .then((resp) => {
        if (!resp.ok) throw new Error(`Failed to load evidence bundle (${resp.status})`);
        return resp.json();
      })
      .then((data: EvidenceBundle) => setBundle(data))
      .catch((err) => setBundleError(err instanceof Error ? err.message : String(err)));
  }, []);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    if (params.get('audit') === '1') {
      workerClient
        .runAudit()
        .then((res) => {
          window.__RETINAGATE_AUDIT_RESULT__ = { ok: true, ...res };
        })
        .catch((err) => {
          window.__RETINAGATE_AUDIT_RESULT__ = {
            ok: false,
            error: err instanceof Error ? err.message : String(err),
          };
        });
    }
  }, []);

  function navigate(next: PageId) {
    setPage(next);
    window.location.hash = next === 'home' ? '' : `#/${next}`;
  }

  return (
    <>
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>
      <div className="disclaimer-banner" id="research-disclaimer">
        <strong>Research Prototype Only:</strong> RetinaGate computes experimental diabetic
        retinopathy research estimates in your browser. It does not diagnose disease and is for
        research evaluation only.
      </div>

      <header className="site-header">
        <div className="header-inner">
          <div className="brand">
            <span className="brand-title">RetinaGate</span>
            <span className="brand-tag">Browser-Local ONNX · Research Only</span>
          </div>
          <nav aria-label="Primary navigation">
            <ul className="nav-list">
              {(
                [
                  ['home', 'Home'],
                  ['try', 'Try it'],
                  ['evidence', 'Evidence'],
                  ['method', 'Method, Data & Limitations'],
                ] as const
              ).map(([id, label]) => (
                <li key={id}>
                  <button
                    type="button"
                    className="nav-btn"
                    aria-current={page === id ? 'page' : undefined}
                    onClick={() => navigate(id)}
                  >
                    {label}
                  </button>
                </li>
              ))}
            </ul>
          </nav>
        </div>
      </header>

      <main id="main-content" className="container">
        {bundleError && (
          <div className="alert alert-danger" role="alert">
            Error loading development evidence bundle: {bundleError}
          </div>
        )}
        {!bundle && !bundleError && (
          <div className="card" role="status">
            Loading RetinaGate configuration and verified development evidence...
          </div>
        )}
        {bundle && page === 'home' && <HomePage bundle={bundle} onNavigate={navigate} />}
        {bundle && page === 'try' && <TryItPage bundle={bundle} />}
        {bundle && page === 'evidence' && <EvidencePage bundle={bundle} />}
        {bundle && page === 'method' && <MethodPage bundle={bundle} />}
      </main>

      <footer className="site-footer">
        RetinaGate · IDRiD (CC BY 4.0) · 100% browser-local WASM inference · CORAL: not
        implemented/evaluated · Conformal: NOT RUN · M8 held-out: COMPLETED ONCE (frozen; no
        rerun)
      </footer>
    </>
  );
}
