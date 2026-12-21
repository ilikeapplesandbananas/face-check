import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./app/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"DM Sans"', "ui-sans-serif", "system-ui", "sans-serif"],
        display: ['"Newsreader"', "Georgia", "serif"],
      },
      colors: {
        paper: "#f4efe6",
        masthead: "#fbf8f1",
        ink: "#2c2331",
        muted: "#655b67",
        line: "#ddd4dc",
        accent: {
          DEFAULT: "#654186",
          hover: "#503369",
          tint: "#ede3f2",
          wash: "#f8f4fa",
          edge: "#9d86aa",
        },
        guide: {
          DEFAULT: "#34233f",
          copy: "#f5edf8",
          line: "#826993",
          mark: "#d9bce8",
        },
        amber: "#f0cc84",
        notice: {
          DEFAULT: "#fbefd9",
          ink: "#704715",
        },
      },
    },
  },
  plugins: [],
};

export default config;
