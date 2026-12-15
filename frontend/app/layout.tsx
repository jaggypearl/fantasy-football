import type { Metadata, Viewport } from "next";
import { Archivo } from "next/font/google";
import Sidebar from "@/components/Sidebar";
import "./globals.css";

// One family for the whole site. Archivo is variable in width as well as weight, so headings and numbers use
// its condensed cut (font-stretch in globals.css) and body text the normal one, without a second typeface.
const archivo = Archivo({
  subsets: ["latin"],
  axes: ["wdth"],
  display: "swap",
  variable: "--font-archivo",
});

export const metadata: Metadata = {
  title: "Fantasy Projections",
  description: "Weekly PPR projections for QBs, RBs, WRs and TEs.",
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={archivo.variable}>
      <body>
        <div className="shell">
          <Sidebar />
          <main className="main">
            <div className="content">{children}</div>
          </main>
        </div>
      </body>
    </html>
  );
}
