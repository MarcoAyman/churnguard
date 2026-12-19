/// <reference types="vitest/config" />
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

// base './': relative asset and data URLs, so the same build runs under FastAPI, `vite preview` or any static host.
const api = process.env.CHURNGUARD_API ?? 'http://127.0.0.1:8000';

export default defineConfig({
  plugins: [react()],
  base: './',
  server: { host: '127.0.0.1', port: 5173, proxy: { '/api': api } },
  // No proxy in preview: it serves the snapshot, so /api/health must not reach a backend.
  preview: { proxy: {} },
  build: { outDir: 'dist' },
  test: { environment: 'node', include: ['src/**/*.test.ts'] },
});
