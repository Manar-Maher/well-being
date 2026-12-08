import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import csv
from datetime import datetime
import json
from pathlib import Path
from time import monotonic
from threading import Event, Lock, Thread
from subprocess import check_call, CalledProcessError
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile
from zoneinfo import ZoneInfo
from urllib.parse import urlsplit

import spidev

MOTION_THRESHOLD = 120
LED_SECONDS = 3
LED_GPIO = 17
LIGHT_LED_GPIO = 5
ADC_REFERENCE = 3.3
SAMPLE_SECONDS = 0.25
LOG_DIR = Path.home() / "iot-motion-log"
CAIRO = ZoneInfo("Africa/Cairo")
PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Smart Energy Dashboard</title>
  <style>
    :root {
      color-scheme: dark;
      --surface: #111f2e;
      --border: #2a3b4e;
      --text: #f0f6fb;
      --muted: #adbdce;
      --mint: #81edbb;
      --amber: #ffcf83;
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: radial-gradient(ellipse at 15% 0%, #17354a, #0b1521 60%); color: var(--text); font: 16px/1.5 system-ui, sans-serif; min-height: 100vh; }
    main { width: min(100% - 36px, 960px); margin: auto; padding: clamp(34px, 8vw, 86px) 0 50px; }
    header { display: flex; justify-content: space-between; align-items: end; flex-wrap: wrap; gap: 20px; margin-bottom: 30px; }
    h1 { font-size: clamp(2.1rem, 5.8vw, 3.65rem); line-height: 1.05; letter-spacing: -.065em; margin: 0; max-width: 690px; }
    h2 { margin: 0; font-size: 1rem; font-weight: 600; }
    .status { display: inline-flex; align-items: center; gap: 8px; font-size: .83rem; color: var(--muted); }
    .status::before { content: ""; width: 9px; height: 9px; border-radius: 50%; background: currentColor; }
    .status[data-live="true"] { color: var(--mint); }
    .cards { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
    .card { min-width: 0; background: var(--surface); border: 1px solid var(--border); border-radius: 20px; padding: clamp(19px, 4vw, 30px); }
    .card-heading { display: flex; justify-content: space-between; align-items: center; gap: 12px; color: var(--muted); }
    .chip { font: .75rem ui-monospace, monospace; }
    .value { display: block; margin: 10px 0 12px; font-size: clamp(1.6rem, 4vw, 2.4rem); line-height: 1.16; font-weight: 700; letter-spacing: -.035em; overflow-wrap: anywhere; }
    #motion[data-active="true"] { color: var(--mint); }
    #led[data-active="true"] { color: var(--amber); }
    .detail { color: var(--muted); font-size: .91rem; margin: 0; }
    .detail output { color: var(--text); margin-left: .35rem; font-variant-numeric: tabular-nums; }
    meter { width: 100%; height: 11px; display: block; margin-top: 16px; }
    meter::-webkit-meter-bar { background: #233446; border: 0; }
    meter::-webkit-meter-optimum-value { background: var(--mint); }
    .current { margin-top: 16px; display: flex; gap: 12px; justify-content: space-between; flex-wrap: wrap; }
    .light-reading { min-width: min(100%, 175px); }
    .logs { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 22px; }
    .logs a, .logs button { font-family: inherit; cursor: pointer; background: #192c3d; border: 1px solid #36516b; color: var(--text); border-radius: 10px; padding: 9px 14px; text-decoration: none; font-size: .9rem; }
    .logs a:hover, .logs button:hover { border-color: var(--mint); }
    a:focus-visible { outline: 2px solid var(--mint); outline-offset: 3px; }
    [hidden] { display: none !important; }
    @media (max-width: 580px) { .cards { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Smart Energy Dashboard</h1>
      <span id="connection" class="status" role="status">Connecting</span>
    </header>
    <section class="cards" aria-label="Live readings">
      <article class="card">
        <div class="card-heading"><h2>Motion sensor</h2><span class="chip">ADC 1 · CH0</span></div>
        <output id="motion" class="value" aria-live="polite">Waiting for reading</output>
        <p class="detail">Raw ADC reading <output id="raw">—</output></p>
        <meter id="level" aria-label="Raw ADC reading" min="0" max="1023" value="0" hidden></meter>
      </article>
      <article class="card">
        <div class="card-heading"><h2>LED</h2><span class="chip">GPIO17</span></div>
        <output id="led" class="value" aria-live="polite">—</output>
        <p class="detail">Last changed (Cairo) <output id="led-time">—</output></p>
      </article>
    </section>
    <section class="card current" aria-label="Light sensor">
      <div>
        <h2>Light sensor <span class="chip">ADC 1 · CH1</span></h2>
        <p class="detail">Cover the sensor, then shine a flashlight on it.</p>
      </div>
      <div class="light-reading">
        <p class="detail">Raw ADC reading <output id="light">Waiting for reading</output></p>
        <meter id="light-level" aria-label="Light ADC reading" min="0" max="1023" value="0" hidden></meter>
      </div>
    </section>
    <section id="light-controls" class="card current" aria-label="Light test LED" hidden>
      <div>
        <h2>Light test LED · GPIO5</h2>
        <p class="detail">LED <output id="light-led">—</output></p>
        <p class="detail" id="calibration" role="status">Cover the LDR and capture dark.</p>
      </div>
      <div class="logs">
        <button type="button" data-calibration="dark">Capture dark</button>
        <button type="button" data-calibration="bright">Capture bright</button>
      </div>
    </section>
    <section class="card current" aria-label="Current sensor">
      <h2>Current sensor</h2><output id="current" class="detail">Not enabled</output>
    </section>
    <nav class="logs" aria-label="Excel logs">
      <a href="/motion_log.xlsx">Download motion log (.xlsx)</a>
      <a id="led-log" href="/led_log.xlsx" hidden>Download LED log (.xlsx)</a>
    </nav>
  </main>
  <script>
    const field = id => document.getElementById(id);
    function show(id, value) {
      const element = field(id);
      if (element.textContent !== String(value)) element.textContent = value;
    }
    async function update() {
      try {
        const response = await fetch('/api/motion', {cache: 'no-store'});
        const reading = await response.json();
        if (!response.ok) throw new Error(reading.error);
        show('connection', 'Live');
        field('connection').dataset.live = 'true';
        show('motion', reading.motion ? 'Motion detected' : 'No motion');
        field('motion').dataset.active = reading.motion;
        show('raw', reading.raw);
        field('level').hidden = false;
        field('level').value = reading.raw;
        show('led', reading.led);
        field('led').dataset.active = reading.led === 'ON';
        show('led-time', reading.led_time ? reading.led_time.slice(0, 19).replace('T', ' ') : '—');
        field('led-log').hidden = !reading.led_enabled;
        show('current', reading.current);
        show('light', reading.light ?? reading.light_status);
        field('light-level').hidden = reading.light === null;
        field('light-controls').hidden = !reading.light_led_enabled;
        show('light-led', reading.light_led);
        if (reading.light !== null) field('light-level').value = reading.light;
      } catch (error) {
        show('connection', 'Unavailable');
        field('connection').dataset.live = 'false';
        show('motion', error.message || 'Dashboard unavailable');
        for (const id of ['raw', 'led', 'led-time', 'current', 'light']) show(id, '—');
        for (const id of ['motion', 'led']) field(id).dataset.active = 'false';
        field('level').hidden = true;
        field('light-level').hidden = true;
      } finally {
        setTimeout(update, 500);
      }
    }
    for (const button of document.querySelectorAll('[data-calibration]')) {
      button.addEventListener('click', async () => {
        try {
          const response = await fetch('/api/light/calibrate/' + button.dataset.calibration, {method: 'POST'});
          const result = await response.json();
          show('calibration', result.message);
        } catch {
          show('calibration', 'Could not save the reading. Try again.');
        }
      });
    }
    update();
  </script>
</body>
</html>
"""


def read_adc(chip_select=0, channel=0):
    spi = spidev.SpiDev()
    try:
        spi.open(0, chip_select)
        spi.max_speed_hz = 100_000
        data = spi.xfer2([0x01, 0x80 | (channel << 4), 0x00])
        return ((data[1] & 0x03) << 8) | data[2]
    finally:
        spi.close()


def write_workbook(history, destination, sheet_name="Motion Log"):
    """Build an Excel workbook from the durable transition history."""
    temp = destination.with_suffix(".tmp")
    package = "http://schemas.openxmlformats.org/package/2006"
    office = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    sheet = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    with ZipFile(temp, "w", ZIP_DEFLATED) as book:
        book.writestr("[Content_Types].xml", f"""
<Types xmlns="{package}/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
</Types>""")
        book.writestr("_rels/.rels", f'<Relationships xmlns="{package}/relationships"><Relationship Id="rId1" Type="{office}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        book.writestr("xl/workbook.xml", f'<workbook xmlns="{sheet}" xmlns:r="{office}"><sheets><sheet name="{sheet_name}" sheetId="1" r:id="rId1"/></sheets></workbook>')
        book.writestr("xl/_rels/workbook.xml.rels", f'<Relationships xmlns="{package}/relationships"><Relationship Id="rId1" Type="{office}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>')
        with history.open(newline="", encoding="utf-8") as source:
            rows = ['<row>' + ''.join(
                f'<c t="inlineStr"><is><t>{escape(value)}</t></is></c>'
                for value in row
            ) + '</row>' for row in csv.reader(source)]
        book.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{sheet}"><cols><col min="1" max="2" width="28" customWidth="1"/></cols><sheetData>' + ''.join(rows) + '</sheetData></worksheet>')
    temp.replace(destination)


class MotionLED:
    def __init__(self, directory):
        self.history = directory / "led_history.csv"
        self.workbook = directory / "led_log.xlsx"
        if not self.history.exists():
            self.append("Time (Cairo)", "LED State")
        self.state = None
        self.changed = None
        self.off_at = None
        self.previous_high = False
        self.set_state("OFF")

    def append(self, timestamp, state):
        with self.history.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow([timestamp, state])

    def set_state(self, state):
        if state == self.state:
            return
        level = "dh" if state == "ON" else "dl"
        check_call(["pinctrl", "set", str(LED_GPIO), "op", level])
        self.state = state
        self.changed = datetime.now(CAIRO).isoformat(timespec="seconds")
        self.append(self.changed, state)
        write_workbook(self.history, self.workbook, sheet_name="LED Log")

    def update(self, now, high):
        if self.off_at is not None and now >= self.off_at:
            self.set_state("OFF")
            self.off_at = None
        if high and not self.previous_high and self.off_at is None:
            self.off_at = now + LED_SECONDS
            self.set_state("ON")
        if high is not None:
            self.previous_high = high


class MotionMonitor:
    def __init__(self, directory, enable_led=False, enable_current=False, enable_light=False):
        directory.mkdir(parents=True, exist_ok=True)
        self.history = directory / "history.csv"
        self.workbook = directory / "motion_log.xlsx"
        if not self.history.exists():
            self.append("Time (Cairo)", "State")
        write_workbook(self.history, self.workbook)
        self.raw = None
        self.motion = False
        self.state = None
        self.workbook_pending = False
        self.last_error = None
        self.led = MotionLED(directory) if enable_led else None
        self.enable_current = enable_current
        self.current = "Not enabled"
        self.enable_light = enable_light
        self.light = None
        self.light_status = "Waiting for reading" if enable_light else "Not enabled"

    def append(self, timestamp, state):
        with self.history.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow([timestamp, state])

    def sample(self):
        now = monotonic()
        try:
            self.raw = read_adc()
        except OSError:
            self.raw = None
            self.light = None
            self.motion = False
            self.last_error = "ADC unavailable"
            self.sample_led(now, None)
            return
        self.last_error = None
        high = self.raw >= MOTION_THRESHOLD
        self.sample_led(now, high)
        if self.enable_light:
            try:
                self.light = read_adc(channel=1)
            except OSError:
                self.light = None
                self.light_status = "ADC unavailable"
        if self.enable_current:
            try:
                raw_current = read_adc(1)
                voltage = raw_current * ADC_REFERENCE / 1024
                self.current = f"ADC2 raw {raw_current} | CH0 {voltage:.3f} V | Sensor OUT ≈ {2 * voltage:.3f} V"
            except OSError:
                self.current = "ADC2 unavailable"
        self.motion = high
        state = "Motion detected" if self.motion else "No motion"
        try:
            if state != self.state:
                self.append(datetime.now(CAIRO).isoformat(timespec="seconds"), state)
                self.state = state
                self.workbook_pending = True
            if self.workbook_pending:
                write_workbook(self.history, self.workbook)
                self.workbook_pending = False
        except OSError as exc:
            self.last_error = "Excel log unavailable"
            print(f"Excel log error: {exc}", flush=True)


    def sample_led(self, now, high):
        if self.led:
            try:
                self.led.update(now, high)
            except (OSError, CalledProcessError) as exc:
                self.last_error = "LED or LED log unavailable"
                print(f"LED error: {exc}", flush=True)


def set_light_led(on):
    level = "dh" if on else "dl"
    check_call(["pinctrl", "set", str(LIGHT_LED_GPIO), "op", level])


def reading_snapshot(monitor, light_led_enabled, light_led_state):
    return {
        "raw": monitor.raw,
        "motion": monitor.motion,
        "led_enabled": monitor.led is not None,
        "led": monitor.led.state if monitor.led else "Disabled",
        "led_time": monitor.led.changed if monitor.led else None,
        "current": monitor.current,
        "light": monitor.light,
        "light_status": monitor.light_status,
        "light_led_enabled": light_led_enabled,
        "light_led": ("ON" if light_led_state else "OFF") if light_led_enabled else "Disabled",
        "error": monitor.last_error,
    }


def sample_sensors(server, stop_event):
    """Own the SPI bus and publish complete readings to the web server."""
    light_led_state = False
    try:
        if server.light_led_enabled:
            set_light_led(False)
        while not stop_event.is_set():
            started_at = monotonic()
            server.monitor.sample()
            with server.reading_lock:
                threshold = server.light_threshold

            if server.light_led_enabled:
                light = server.monitor.light
                should_turn_on = threshold is not None and light is not None and light < threshold
                if should_turn_on != light_led_state:
                    set_light_led(should_turn_on)
                    light_led_state = should_turn_on

            reading = reading_snapshot(server.monitor, server.light_led_enabled, light_led_state)
            with server.reading_lock:
                server.latest_reading = reading
            stop_event.wait(max(0, SAMPLE_SECONDS - (monotonic() - started_at)))
    except Exception as exc:
        with server.reading_lock:
            server.latest_reading = {"error": f"Sensor worker stopped: {exc}"}
        print(f"Sensor worker stopped: {exc}", flush=True)
    finally:
        try:
            if server.light_led_enabled:
                set_light_led(False)
        finally:
            if server.monitor.led:
                server.monitor.led.set_state("OFF")


def start_sensor_thread(server):
    stop_event = Event()
    worker = Thread(target=sample_sensors, args=(server, stop_event), name="sensor-reader")
    worker.start()
    return stop_event, worker


def stop_sensor_thread(stop_event, worker):
    stop_event.set()
    worker.join()


def calibrate_light(server, kind):
    with server.reading_lock:
        reading = server.latest_reading
        light = reading.get("light") if reading else None
        if light is None or reading.get("error"):
            return 409, "Wait for a valid light reading."
        if kind == "dark":
            server.dark_light = light
            server.light_threshold = None
            return 200, f"Dark captured ({light}). Shine a flashlight and capture bright."
        if server.dark_light is None:
            return 409, "Capture dark first."
        if light - server.dark_light < 2:
            return 409, "The bright reading must be higher. Shine the light closer and try again."
        server.light_threshold = (server.dark_light + light) / 2
        return 200, f"Dark {server.dark_light}, bright {light}. LED turns on below {server.light_threshold:g}."


class DashboardServer(HTTPServer):
    def __init__(self, address, directory, light_led=False, **options):
        super().__init__(address, DashboardHandler)
        self.reading_lock = Lock()
        self.latest_reading = None
        self.light_led_enabled = light_led
        self.dark_light = None
        self.light_threshold = None
        try:
            self.monitor = MotionMonitor(directory, **options)
        except Exception:
            self.server_close()
            raise


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        if path in ("/", "/visualization"):
            self.respond(200, "text/html", PAGE)
        elif path == "/api/motion":
            with self.server.reading_lock:
                reading = self.server.latest_reading
            if reading is None:
                reading = {"error": "Waiting for the first sensor reading"}
            self.respond(503 if reading["error"] else 200, "application/json", json.dumps(reading))
        elif path == "/motion_log.xlsx":
            self.respond(
                200, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                self.server.monitor.workbook.read_bytes(),
                filename="motion_log.xlsx",
            )
        elif path == "/led_log.xlsx" and self.server.monitor.led:
            self.respond(
                200, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                self.server.monitor.led.workbook.read_bytes(),
                filename="led_log.xlsx",
            )
        else:
            self.send_error(404)

    def do_POST(self):
        path = urlsplit(self.path).path
        if self.server.light_led_enabled and path in ("/api/light/calibrate/dark", "/api/light/calibrate/bright"):
            status, message = calibrate_light(self.server, path.rsplit("/", 1)[1])
            self.respond(status, "application/json", json.dumps({"message": message}))
        else:
            self.send_error(404)

    def respond(self, status, content_type, body, filename=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
            content_type += "; charset=utf-8"
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_request(self, code="-", size="-"):
        if urlsplit(self.path).path != "/api/motion":
            super().log_request(code, size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--led", action="store_true")
    parser.add_argument("--light", action="store_true")
    parser.add_argument("--light-led", action="store_true")
    parser.add_argument("--current", action="store_true")
    args = parser.parse_args()
    with DashboardServer(("0.0.0.0", 5000), LOG_DIR,
                         enable_led=args.led, enable_current=args.current,
                         enable_light=args.light or args.light_led,
                         light_led=args.light_led) as server:
        stop_event, worker = start_sensor_thread(server)
        print("Running on port 5000. Press Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever(poll_interval=SAMPLE_SECONDS)
        except KeyboardInterrupt:
            pass
        finally:
            stop_sensor_thread(stop_event, worker)
