import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the UI calls /api/* which is proxied to the local Python API.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8765",
        changeOrigin: false,
        rewrite: (p) => p.replace(/^\/api/, ""),
      },
    },
  },
});
