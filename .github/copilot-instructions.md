## Purpose

Short guidance to help AI coding agents be productive in this Vite + React Codespaces starter.

## Big picture

- This is a small single-page React app bootstrapped for Codespaces using Vite. Key app sources live under `src/` and static assets live under `public/`.
- Dev server: `npm start` launches Vite on port 3000 (see `package.json` "start" script). Build uses `vite build` (script `build`). Tests run with Vitest (`test` script).
- Module type is ESM (`"type": "module"` in `package.json`) and the Vite config enables the React plugin: `vite.config.js` -> `plugins: [react()]`.

## Where to look (quick links)

- App entry: `src/index.jsx` — renders `<App />` and initializes reporting (`reportWebVitals`).
- Main component: `src/App.jsx` — example UI and where the template text points users to edit.
- Tests: `src/App.test.jsx` — demonstrates Vitest + @testing-library/react usage (jsdom environment configured in `vite.config.js`).
- Build/dev: `package.json` scripts (`start`, `build`, `preview`, `test`).
- Static assets & Web Manifest: `public/manifest.json` and other files in `public/`.

## How to run (explicit)

- Start dev server (Codespaces already runs this sometimes): `npm start` — runs `BROWSER=none WDS_SOCKET_PORT=0 vite --port 3000` and serves at http://localhost:3000.
- Run tests: `npm test` — invokes `vitest`. Tests use `jsdom` and the project includes `@testing-library/react` in `dependencies`.
- Build for production: `npm run build` — runs `vite build` and produces output in the standard Vite `dist/` folder.

## Project-specific conventions & patterns

- Files are ESM; prefer `import`/`export` (see `type: "module"`).
- Use React + JSX (`.jsx` files). New components should go in `src/` (consider `src/components/` if adding more structure).
- Tests use Vitest with `globals: true` and `environment: 'jsdom'` (configured in `vite.config.js`). Follow the pattern in `src/App.test.jsx` (Vitest + Testing Library).
- Static assets referenced in JSX (e.g., `img src="Octocat.png"`) should be placed in `public/` or imported from `src/assets` when bundling is desired.
- Lint config: `eslintConfig` extends `react-app` and `react-app/jest` — follow typical CRA rules.

## Integration points & external dependencies

- Primary runtime dependencies: `react`, `react-dom`, `web-vitals` and testing libs (`@testing-library/*`).
- Dev tools: `vite`, `@vitejs/plugin-react`, `vitest`, and `jsdom`.
- `package.json` contains an `overrides` field — note this is used to force certain package versions; don't remove without checking why it was added.

## Helpful examples to reference

- To add a simple component: create `src/components/Foo.jsx`, export default and import in `src/App.jsx`.
- To add a test: follow `src/App.test.jsx` pattern — import `render` and `screen` from `@testing-library/react`, then `render(<YourComp />)` and assert with `screen` queries.

## Small editing rules for agents

- Keep changes minimal and focused. This is a small demo app; avoid large refactors without an explicit request.
- When changing scripts in `package.json`, preserve existing env-vars used for Codespaces: `BROWSER=none` and `WDS_SOCKET_PORT=0` in the `start` script.
- Preserve `type: "module"` unless migrating the whole repo to CommonJS.

## What to avoid / gotchas

- The README still contains some Create-React-App phrasing (e.g., mentions `build` folder). Rely on `package.json` and `vite.config.js` for accurate behaviour.
- `vite build` outputs to `dist/` by default — do not assume CRA `build/` folder.

## When you open a PR

- Include: change summary, the affected files list, and the minimal commands to validate (e.g., `npm start` and `npm test`).

---
If anything here is unclear or you want more detail (CI, deploy targets, or an expanded test guide), tell me which area to expand and I’ll update this file.