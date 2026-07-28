import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// base: "./" so the built assets resolve under FastAPI StaticFiles mounted at "/".
export default defineConfig({
  plugins: [react()],
  base: "./",
  build: {
    outDir: "dist",
    emptyOutDir: true,
    chunkSizeWarningLimit: 1200,
  },
  server: {
    // dev-only proxy so `npm run dev` can talk to the live FastAPI backend.
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
});
