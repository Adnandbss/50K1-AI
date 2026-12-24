import "@fontsource-variable/sofia-sans-extra-condensed/wght.css";
import "@fontsource-variable/sofia-sans/wght.css";
import "./style.css";
import { createRoot, hydrateRoot } from "react-dom/client";
import { App } from "./app";
const root = document.getElementById("root")!;
if (root.firstElementChild) hydrateRoot(root, <App />);
else createRoot(root).render(<App />);
