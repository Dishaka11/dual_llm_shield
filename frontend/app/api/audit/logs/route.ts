import { NextRequest, NextResponse } from "next/server";
import { getGatewayAuthHeaders } from "../../../lib/gatewayAuth";

const BACKEND_URL = process.env.BACKEND_URL ?? "http://127.0.0.1:8000";

export async function GET(request: NextRequest) {
  try {
    const query = request.nextUrl.searchParams.toString();
    const upstream = await fetch(`${BACKEND_URL}/api/audit/logs${query ? `?${query}` : ""}`, {
      cache: "no-store",
      headers: getGatewayAuthHeaders(),
    });
    const body = await upstream.text();
    return new NextResponse(body, {
      status: upstream.status,
      headers: {
        "Content-Type": upstream.headers.get("content-type") ?? "application/json",
      },
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Audit proxy failure";
    return NextResponse.json({ status: "ERROR", detail: message }, { status: 502 });
  }
}
