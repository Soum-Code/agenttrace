import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

// In dev the API runs separately (uvicorn on :8000); in production FastAPI serves the build.
const api = "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { "/analyze": api, "/correct": api, "/health": api },
  },
  test: { environment: "node" },
});
