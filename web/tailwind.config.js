/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        // dataviz reference palette (dark surface instance)
        plane: "#0d0d0d",
        surface: "#161615",
        surface2: "#1f1f1d",
        ink: "#ffffff",
        ink2: "#eef2f7",   // secondary text — near-white, clearly legible
        muted: "#c6ccd6",  // tertiary/labels — light, still bright on the dark surface
        hairline: "rgba(255,255,255,0.10)",
        brand: "#3987e5",
        aqua: "#199e70",
        good: "#0ca30c",
        warn: "#fab219",
        crit: "#d03b3b",
      },
      fontFamily: {
        sans: ['system-ui', '-apple-system', '"Segoe UI"', 'Roboto', 'sans-serif'],
      },
      boxShadow: {
        card: "0 1px 0 0 rgba(255,255,255,0.04) inset, 0 8px 24px -12px rgba(0,0,0,0.6)",
      },
    },
  },
  plugins: [],
};
