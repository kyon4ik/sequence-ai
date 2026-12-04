import { lstat, unlink } from 'node:fs/promises';
import { createServer } from 'node:http';
import { createConnection } from 'node:net';
import { Transform } from 'node:stream';
import { handler } from './build/handler.js';
import { allowedPath, maxBody, requestHeaders, responseHeaders, unavailable, upstreamRequest } from './api-proxy.js';

const { HOST = '0.0.0.0', PORT = '3000', SOCKET_PATH, SEQUENCE_API_ORIGIN } = process.env;
const upstreamOrigin = new URL(SEQUENCE_API_ORIGIN || 'http://127.0.0.1:8080');

function json(response, status, message) {
  response.writeHead(status, { 'content-type': 'application/json', 'cache-control': 'no-store' });
  response.end(JSON.stringify({ message }));
}

function proxy(request, response) {
  if (!allowedPath.test(request.url.split('?', 1)[0])) {
    return json(response, 404, 'The resource is unavailable.');
  }

  const headers = {};
  for (const name of requestHeaders) {
    if (request.headers[name] !== undefined) headers[name] = request.headers[name];
  }
  if (Number(headers['content-length']) > maxBody) {
    request.resume();
    return json(response, 413, 'Limit the JSON body to 4096 bytes.');
  }

  const upstream = upstreamRequest(upstreamOrigin, request.url, request.method, headers, undefined, reply => {
    const forwarded = { 'cache-control': 'no-store' };
    for (const name of responseHeaders) {
      if (reply.headers[name] !== undefined) forwarded[name] = reply.headers[name];
    }
    response.writeHead(reply.statusCode, forwarded);
    reply.on('error', () => response.destroy());
    reply.pipe(response);
  });

  const deadline = setTimeout(() => upstream.destroy(new Error('Game server timed out')), 5000);
  response.on('close', () => {
    clearTimeout(deadline);
    if (!response.writableFinished) upstream.destroy();
  });
  upstream.on('error', () => {
    if (!response.headersSent) json(response, 502, unavailable);
    else if (!response.writableEnded) response.destroy();
  });
  request.on('error', () => upstream.destroy());

  if (request.headers['transfer-encoding'] && headers['content-length'] === undefined) {
    let size = 0;
    const limit = new Transform({
      transform(chunk, _encoding, next) {
        size += chunk.length;
        if (size > maxBody && !response.headersSent) {
          json(response, 413, 'Limit the JSON body to 4096 bytes.');
          upstream.destroy();
        }
        next(null, size <= maxBody ? chunk : undefined);
      }
    });
    request.pipe(limit).pipe(upstream);
  } else if (Number(headers['content-length']) > 0) {
    request.pipe(upstream);
  } else {
    upstream.end();
  }
}

async function clearStaleSocket(path) {
  try {
    if (!(await lstat(path)).isSocket()) return;
    const listening = await new Promise((resolve, reject) => {
      const probe = createConnection(path);
      probe.once('connect', () => {
        probe.end();
        resolve(true);
      });
      probe.once('error', error => {
        if (error.code === 'ECONNREFUSED') resolve(false);
        else reject(error);
      });
    });
    if (!listening) await unlink(path);
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
}

if (SOCKET_PATH) await clearStaleSocket(SOCKET_PATH);
const server = createServer({ headersTimeout: 5000, requestTimeout: 10000 }, (request, response) => {
  if (request.url.startsWith('/api/')) proxy(request, response);
  else handler(request, response);
});
server.listen(SOCKET_PATH || { host: HOST, port: Number(PORT) }, () => {
  console.log('Listening on ' + (SOCKET_PATH || `${HOST}:${PORT}`));
});

for (const signal of ['SIGINT', 'SIGTERM']) {
  process.once(signal, () => {
    server.close();
    const deadline = setTimeout(() => server.closeAllConnections(), 5000);
    deadline.unref();
  });
}
