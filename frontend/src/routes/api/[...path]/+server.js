import { env } from '$env/dynamic/private';
import { error } from '@sveltejs/kit';
import { Readable } from 'node:stream';
import {
  allowedPath, maxBody, requestHeaders, responseHeaders, unavailable, upstreamRequest
} from '../../../../api-proxy.js';

async function forward({ request, params, url }) {
  const path = '/api/' + params.path;
  if (!allowedPath.test(path)) error(404);

  const headers = {};
  for (const name of requestHeaders) {
    if (name !== 'content-length' && request.headers.has(name)) headers[name] = request.headers.get(name);
  }
  let body;
  if (request.method === 'POST') {
    try {
      body = await readBody(request);
    } catch (err) {
      const tooLarge = err instanceof RangeError || err.status === 413;
      return Response.json(
        { message: tooLarge ? 'Limit the JSON body to 4096 bytes.' : 'Could not read the request body.' },
        { status: tooLarge ? 413 : 400 }
      );
    }
  }
  if (body) headers['content-length'] = body.byteLength;
  try {
    const response = await new Promise((resolve, reject) => {
      const signal = AbortSignal.any([request.signal, AbortSignal.timeout(5000)]);
      const req = upstreamRequest(env.SEQUENCE_API_ORIGIN, path + url.search, request.method, headers, signal, resolve);
      req.on('error', reject);
      req.end(body);
    });
    const replyHeaders = new Headers({ 'cache-control': 'no-store' });
    for (const name of responseHeaders) {
      if (response.headers[name] !== undefined) replyHeaders.set(name, response.headers[name]);
    }
    if (response.statusCode === 204) {
      response.resume();
      return new Response(null, { status: 204, headers: replyHeaders });
    }
    return new Response(Readable.toWeb(response), { status: response.statusCode, headers: replyHeaders });
  } catch {
    return Response.json({ message: unavailable }, { status: 502 });
  }
}

async function readBody(request) {
  if (!request.body) return undefined;

  const reader = request.body.getReader();
  const buffer = new Uint8Array(maxBody);
  let size = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) return size ? buffer.subarray(0, size) : undefined;
      if (size + value.length > maxBody) {
        void reader.cancel().catch(() => {});
        throw new RangeError('Body too large');
      }
      buffer.set(value, size);
      size += value.length;
    }
  } finally {
    reader.releaseLock();
  }
}

export { forward as GET, forward as POST, forward as DELETE };
