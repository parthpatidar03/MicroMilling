import os
from pathlib import Path

root = Path(r"e:\MicroMillingPhase2")

missing_files = [
    "setup.bat",
    "setup.sh",
    "data/raw/T1/S0.jpg",
    "data/raw/T1/S5.jpg",
    "data/raw/T1/S10.jpg",
    "data/raw/T1/S15.jpg",
    "data/raw/T2/S0.jpg",
    "data/raw/T2/S5.jpg",
    "data/raw/T2/S10.jpg",
    "data/raw/T2/S15.jpg",
    "data/raw/T2/S20.jpg",
    "data/raw/T2/S33.jpg",
    "data/raw/T2/S43.jpg",
    "data/raw/T2/S48.jpg",
    "data/raw/T2/S76.jpg",
    "data/raw/T2/S96.jpg",
    "data/raw/T2/S114.jpg",
    "data/raw/T2/S132.jpg",
    "data/raw/T2/S759.jpg",
    "data/raw/T2/S1188.jpg",
    "data/raw/T2/s1320.jpg",
    "data/raw/T2/s1353.jpg",
    "data/raw/T2/s1485.jpg",
    "data/raw/T2/s1947.jpg",
    "data/raw/T3/S0.jpg",
    "data/raw/T3/S5.jpg",
    "data/raw/T3/S53.jpg",
    "data/raw/T3/S81.jpg",
    "data/raw/T3/S99.jpg",
    "data/raw/T3/S132.jpg",
    "ml/models/saved/.gitkeep",
    "ml/__init__.py",
    "ml/config/__init__.py",
    "ml/data/__init__.py",
    "ml/training/__init__.py",
    "ml/training/losses.py",
    "ml/inference/__init__.py",
    "ml/utils/__init__.py",
    "ml/utils/image_utils.py",
    "api/__init__.py",
    "api/routes/__init__.py",
    "api/schemas/__init__.py",
    "scripts/verify_labels.py",
    "client/src/components/WearBadge.jsx",
    "client/src/components/ProtocolInfo.jsx",
    "client/src/styles/index.css",
    "client/package.json",
    "client/vite.config.js",
    "client/index.html",
    "client/src/main.jsx"
]

for f in missing_files:
    p = root / f
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.touch()

# Populate React Boilerplate exactly if empty
pkg = root / "client/package.json"
if pkg.read_text().strip() == "":
    pkg.write_text('''{
  "name": "client",
  "private": true,
  "version": "0.0.0",
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "vite build",
    "preview": "vite preview"
  },
  "dependencies": {
    "react": "^18.2.0",
    "react-dom": "^18.2.0"
  },
  "devDependencies": {
    "@vitejs/plugin-react": "^4.0.3",
    "vite": "^4.4.5",
    "tailwindcss": "^3.3.3",
    "postcss": "^8.4.27",
    "autoprefixer": "^10.4.14"
  }
}''')

vite_cfg = root / "client/vite.config.js"
if vite_cfg.read_text().strip() == "":
    vite_cfg.write_text('''import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
export default defineConfig({
  plugins: [react()],
});''')

html = root / "client/index.html"
if html.read_text().strip() == "":
    html.write_text('''<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>MicroMilling App</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/main.jsx"></script>
  </body>
</html>''')

main_jsx = root / "client/src/main.jsx"
if main_jsx.read_text().strip() == "":
    main_jsx.write_text('''import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App.jsx';
import './styles/index.css';

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);''')

css = root / "client/src/styles/index.css"
if css.read_text().strip() == "":
    css.write_text('''@tailwind base;
@tailwind components;
@tailwind utilities;''')

print("All missing files initialized.")
