import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Keep the dev-only badge off the sidebar.
  devIndicators: { position: "bottom-right" },
};

export default nextConfig;
