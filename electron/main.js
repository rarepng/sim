import { app, BrowserWindow, net, protocol, session } from 'electron';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const SCHEME = 'app';
const HOST = 'sim';
const ENTRY = 'main.html';
const DIST = path.join(import.meta.dirname, '..', 'dist');

const devFlag = process.argv.find((a) => a === '--dev' || a.startsWith('--dev='));
const DEV_URL =
  app.isPackaged || !devFlag
    ? null
    : devFlag.startsWith('--dev=')
      ? devFlag.slice('--dev='.length)
      : 'http://localhost:5173/main.html';

const ISOLATION_HEADERS = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
};

app.commandLine.appendSwitch('force_high_performance_gpu');
if (process.platform === 'linux') {
  app.commandLine.appendSwitch('enable-unsafe-webgpu');
  app.commandLine.appendSwitch('enable-features', 'Vulkan');
}

protocol.registerSchemesAsPrivileged([
  {
    scheme: SCHEME,
    privileges: { standard: true, secure: true, supportFetchAPI: true, corsEnabled: true },
  },
]);

async function serveDist(request) {
  const { host, pathname } = new URL(request.url);
  if (host !== HOST) return new Response('Not found', { status: 404 });

  let rel;
  try {
    rel = decodeURIComponent(pathname === '/' ? `/${ENTRY}` : pathname);
  } catch {
    return new Response('Bad request', { status: 400 });
  }

  const file = path.resolve(DIST, `.${rel}`);
  if (!file.startsWith(DIST + path.sep)) {
    return new Response('Forbidden', { status: 403 });
  }

  let res;
  try {
    res = await net.fetch(pathToFileURL(file).toString());
  } catch {
    return new Response('Not found', { status: 404, headers: ISOLATION_HEADERS });
  }

  const headers = new Headers(res.headers);
  const type = MIME[path.extname(file).toLowerCase()];
  if (type) headers.set('Content-Type', type);
  for (const [name, value] of Object.entries(ISOLATION_HEADERS)) headers.set(name, value);
  return new Response(res.body, { status: res.status, headers });
}

function isOwnUrl(url) {
  const u = new URL(url);
  if (DEV_URL) return u.origin === new URL(DEV_URL).origin;
  return u.protocol === `${SCHEME}:` && u.host === HOST;
}

function createWindow() {
  const win = new BrowserWindow({
    width: 1440,
    height: 900,
    backgroundColor: '#111111',
    show: false,
    autoHideMenuBar: true,
    webPreferences: {
      sandbox: true,
      contextIsolation: true,
      nodeIntegration: false,
      backgroundThrottling: false,
    },
  });

  win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  win.webContents.on('will-navigate', (event, url) => {
    if (!isOwnUrl(url)) event.preventDefault();
  });

  win.once('ready-to-show', () => win.show());
  const url = DEV_URL ?? `${SCHEME}://${HOST}/${ENTRY}`;
  win.loadURL(url).catch((err) => {
    console.error(`Failed to load ${url}`, err);
    win.show();
  });
//   if (DEV_URL) win.webContents.openDevTools({ mode: 'detach' }); // ill just use ctrl+shift+i
}

app.whenReady().then(() => {
  if (DEV_URL) {
    const devOrigin = `${new URL(DEV_URL).origin}/`;
    session.defaultSession.webRequest.onHeadersReceived((details, callback) => {
      if (!details.url.startsWith(devOrigin)) return callback({});
      const responseHeaders = { ...details.responseHeaders };
      for (const [name, value] of Object.entries(ISOLATION_HEADERS)) responseHeaders[name] = [value];
      callback({ responseHeaders });
    });
  } else {
    protocol.handle(SCHEME, serveDist);
  }

  createWindow();

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});
