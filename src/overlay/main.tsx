import React from "react";
import ReactDOM from "react-dom/client";
import { RecordingBar } from "./RecordingBar";
import "./overlay.css";

ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
  <React.StrictMode>
    <RecordingBar />
  </React.StrictMode>,
);
