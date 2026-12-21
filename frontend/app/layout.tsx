import type { Metadata } from "next";
import "./globals.css";

const basePath = process.env.GITHUB_PAGES === "true" ? "/face-check" : "";

export const metadata: Metadata = {
  title: "VeriFace — Image verification",
  description: "Search for similar faces and review their original sources.",
  icons: {
    icon: `${basePath}/favicon.png`,
  },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
