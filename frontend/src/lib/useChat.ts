"use client";

import { useState, useCallback } from "react";
import type { ChatMessage, ChatState } from "./types";

const INITIAL_MESSAGE: ChatMessage = {
  role: "assistant",
  content:
    "Hi! I'm the PartSelect assistant. I can help you with **refrigerator** and **dishwasher** parts — finding parts, checking compatibility, installation guides, and troubleshooting.\n\nSelect your appliance type to get started, or just type your question:",
};

const QUICK_STARTS = [
  "My dishwasher is leaking from the bottom",
  "Tell me about part PS11752778",
  "I need a water filter for my refrigerator",
];

export function useChat() {
  const [state, setState] = useState<ChatState>({
    messages: [INITIAL_MESSAGE],
    isLoading: false,
    error: null,
    appliance: null,
  });

  const setAppliance = useCallback((appliance: "refrigerator" | "dishwasher" | null) => {
    setState((prev) => ({ ...prev, appliance }));
  }, []);

  const sendMessage = useCallback(
    async (text: string) => {
      const trimmed = text.trim();
      if (!trimmed) return;

      const userMsg: ChatMessage = { role: "user", content: trimmed };

      setState((prev) => ({
        ...prev,
        messages: [...prev.messages, userMsg],
        isLoading: true,
        error: null,
      }));

      try {
        const currentMessages = [...state.messages, userMsg];
        const apiMessages = currentMessages
          .filter((m) => !(m === state.messages[0] && m.role === "assistant"))
          .map((m) => ({ role: m.role, content: m.content }));

        const res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            messages: apiMessages,
            appliance: state.appliance,
          }),
        });

        const data = await res.json();
        const assistantMsg: ChatMessage = {
          role: "assistant",
          content: data.content || "Sorry, I couldn't generate a response.",
        };

        setState((prev) => ({
          ...prev,
          messages: [...prev.messages, assistantMsg],
          isLoading: false,
        }));
      } catch {
        setState((prev) => ({
          ...prev,
          isLoading: false,
          error: "Failed to send message. Please try again.",
        }));
      }
    },
    [state.messages, state.appliance]
  );

  const clearChat = useCallback(() => {
    setState({
      messages: [INITIAL_MESSAGE],
      isLoading: false,
      error: null,
      appliance: null,
    });
  }, []);

  return {
    ...state,
    sendMessage,
    clearChat,
    setAppliance,
    quickStarts: QUICK_STARTS,
  };
}
