import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev: browser calls /api/* -> proxied to FastAPI on :8000 (no CORS needed).
// Prod: nginx does the same proxying (see nginx.conf.template).
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: "http://localhost:8000", changeOrigin: true, rewrite: (p) => p.replace(/^\/api/, "") },
    },
  },
  test: { environment: "jsdom", globals: true, setupFiles: "./src/setupTests.js" },
});
