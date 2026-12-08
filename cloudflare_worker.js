// Optional FREE relay (Cloudflare Workers free plan) - use ONLY if GitHub is blocked by KCEX (HTTP 403).
// Forwards read-only GET requests to the public KCEX API. No keys, no orders.
export default {
  async fetch(request) {
    if (request.method !== "GET") return new Response("GET only", { status: 405 });
    const url = new URL(request.url);
    if (!url.pathname.startsWith("/api/v1/")) return new Response("not allowed", { status: 403 });
    const upstream = "https://api.kcex.com" + url.pathname + url.search;
    return fetch(upstream, { headers: { "User-Agent": "Mozilla/5.0", "Accept": "application/json" } });
  },
};
