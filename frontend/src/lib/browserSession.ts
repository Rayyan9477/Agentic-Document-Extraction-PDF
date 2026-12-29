import type { LoginResponse } from '@/types/api';

const accessTokenKey = 'access_token';
const refreshTokenKey = 'refresh_token';
const sessionKey = 'auth_session_id';

export interface BrowserSession {
  id: string;
  accessToken: string;
  refreshToken: string;
}

export function getAccessToken() {
  return typeof window === 'undefined' ? null : window.localStorage.getItem(accessTokenKey);
}

export function getRefreshToken() {
  return typeof window === 'undefined' ? null : window.localStorage.getItem(refreshTokenKey);
}

export function getBrowserSession(): BrowserSession | null {
  const accessToken = getAccessToken();
  const refreshToken = getRefreshToken();
  if (!accessToken || !refreshToken) return null;
  let id = window.localStorage.getItem(sessionKey);
  if (!id) {
    id = newSessionId();
    window.localStorage.setItem(sessionKey, id);
  }
  return { id, accessToken, refreshToken };
}

function newSessionId() {
  return Array.from(window.crypto.getRandomValues(new Uint32Array(4)), (part) => part.toString(16).padStart(8, '0')).join('');
}

function saveTokens(tokens: LoginResponse) {
  window.localStorage.setItem(accessTokenKey, tokens.access_token);
  window.localStorage.setItem(refreshTokenKey, tokens.refresh_token);
}

export function startBrowserSession(tokens: LoginResponse) {
  window.localStorage.setItem(sessionKey, newSessionId());
  saveTokens(tokens);
}

export function replaceSessionTokens(session: BrowserSession, tokens: LoginResponse) {
  if (isCurrentBrowserSession(session)) saveTokens(tokens);
}

export function isCurrentBrowserSession(session: BrowserSession) {
  const current = getBrowserSession();
  return current?.id === session.id && current.refreshToken === session.refreshToken;
}

export function clearBrowserSession() {
  if (typeof window === 'undefined') return;
  window.localStorage.removeItem(sessionKey);
  window.localStorage.removeItem(accessTokenKey);
  window.localStorage.removeItem(refreshTokenKey);
}
