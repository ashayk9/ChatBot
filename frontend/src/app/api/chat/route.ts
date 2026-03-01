import { NextRequest, NextResponse } from "next/server";

const BACKEND_URL = process.env.NEXT_PUBLIC_BACKEND_URL || "http://localhost:8000";

export async function POST(req: NextRequest) {
  try {
    const body = await req.json();

    const res = await fetch(`${BACKEND_URL}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages: body.messages,
        appliance: body.appliance || null,
      }),
    });

    if (!res.ok) {
      const text = await res.text();
      return NextResponse.json(
        { content: "Backend error. Please try again.", error: text },
        { status: res.status }
      );
    }

    const data = await res.json();
    return NextResponse.json(data);
  } catch {
    return NextResponse.json(
      { content: "Unable to reach the chat service. Please try again." },
      { status: 502 }
    );
  }
}
