import { env } from '$env/dynamic/private';
import { error } from '@sveltejs/kit';

async function forward({ request, params }) {
  if (!/^(agents|matches(?:\/[a-f0-9]{32}(?:\/actions)?)?)$/.test(params.path)) error(404);
  const headers = new Headers();
  for (const name of ['authorization', 'content-type']) {
    if (request.headers.has(name)) headers.set(name, request.headers.get(name));
  }
  const url = new URL('/api/' + params.path, env.SEQUENCE_API_ORIGIN || 'http://127.0.0.1:8080');
  try {
    const response = await fetch(url, {
      method: request.method, headers, redirect: 'error',
      body: request.method === 'POST' ? await request.text() : undefined
    });
    return new Response(response.body, { status: response.status, headers: {
      'content-type': 'application/json', 'cache-control': 'no-store'
    } });
  } catch {
    return Response.json({ message: 'Game server unavailable. Check the connection and try again.' }, { status: 502 });
  }
}

export { forward as GET, forward as POST, forward as DELETE };
