import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  build: { chunkSizeWarningLimit: 900 },
  server: { proxy: { "/socket": { target: "ws://127.0.0.1:8300", ws: true, changeOrigin: true, rewriteWsOrigin: true } } },
});
