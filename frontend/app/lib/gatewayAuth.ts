export function getGatewayAuthHeaders(): Record<string, string> {
  const headers: Record<string, string> = {};
  const apiKey = process.env.SHIELD_API_KEY;

  if (apiKey) {
    headers["X-Shield-Api-Key"] = apiKey;
  }

  return headers;
}
