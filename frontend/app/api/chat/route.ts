import { NextRequest, NextResponse } from "next/server";
import { getGatewayAuthHeaders } from "../../lib/gatewayAuth";

const BACKEND_URL = process.env.BACKEND_URL ?? "http://127.0.0.1:8000";

export async function POST(request: NextRequest) {
  try {
    const body = await request.text();
    const upstream = await fetch(`${BACKEND_URL}/api/chat`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...getGatewayAuthHeaders(),
      },
      body,
      cache: "no-store",
    });

    const responseBody = await upstream.text();

    return new NextResponse(responseBody, {
      status: upstream.status,
      headers: {
        "Content-Type": upstream.headers.get("content-type") ?? "application/json",
      },
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Gateway routing failure";
    return NextResponse.json(
      {
        status: "ERROR",
        response: "Failed to route traffic through the security proxy node.",
        detail: message,
      },
      { status: 502 },
    );
  }
}
