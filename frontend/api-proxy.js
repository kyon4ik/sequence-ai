import http from 'node:http';
import https from 'node:https';

export const maxBody = 4096;
export const allowedPath = /^\/api\/(agents|matches(?:\/[a-f0-9]{32}(?:\/actions)?)?|queue\/[a-f0-9]{32})$/;
export const requestHeaders = ['authorization', 'content-type', 'content-length'];
export const responseHeaders = ['content-type', 'content-length', 'retry-after', 'allow'];
export const unavailable = 'Game server unavailable. Check the connection and try again.';
const poolOptions = { keepAlive: true, maxSockets: 128, scheduling: 'fifo' };
const httpAgent = new http.Agent(poolOptions);
const httpsAgent = new https.Agent(poolOptions);

export function upstreamRequest(origin, path, method, headers, signal, receive) {
  const url = new URL(path, origin || 'http://127.0.0.1:8080');
  const secure = url.protocol === 'https:';
  const transport = secure ? https : http;
  const agent = secure ? httpsAgent : httpAgent;
  return transport.request(url, { method, headers, agent, signal }, receive);
}
