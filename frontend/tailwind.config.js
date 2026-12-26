export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["var(--font-ui)"],
        mono: ["var(--font-ui)"],
        display: ["var(--font-display)"],
      },
    },
  },
  plugins: [],
};
