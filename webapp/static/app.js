// CoinCounter: subir o tomar una foto, comprimirla en el navegador, enviarla y mostrar el resultado.
const LIMITE_MB = 15;
const LADO_MAX = 1600;        // px: el servidor la reduce a 640 × 480; 1600 deja margen y pesa ~300 KB
const COLORES = { "5c": "#b4643c", "10c": "#c79a2c", "25c": "#8a6d1f", "50c": "#6b7480", "1R": "#08806a" };
const NOMBRES = { "5c": "5 centavos", "10c": "10 centavos", "25c": "25 centavos", "50c": "50 centavos", "1R": "1 real" };
const VALOR = { "5c": 5, "10c": 10, "25c": 25, "50c": 50, "1R": 100 };

const $ = (id) => document.getElementById(id);
const herramienta = $("herramienta");
const zona = $("zona");
let respuesta = null;
let metodo = "yolo";

const reales = (c) => "R$ " + (c / 100).toFixed(2).replace(".", ",");

function mostrar(vista) {
  herramienta.dataset.estado = vista;
  herramienta.querySelectorAll("[data-vista]").forEach((el) => { el.hidden = el.dataset.vista !== vista; });
}

function error(texto) {
  $("texto-error").textContent = texto;
  mostrar("error");
}

// La cámara solo se ofrece en equipos táctiles: en escritorio "capture" abriría el selector de archivos igual
if (window.matchMedia("(pointer: coarse)").matches) $("boton-camara").hidden = false;

for (const id of ["archivo", "camara"]) {
  $(id).addEventListener("change", (e) => { if (e.target.files[0]) procesar(e.target.files[0]); e.target.value = ""; });
}
["dragenter", "dragover"].forEach((t) => zona.addEventListener(t, (e) => { e.preventDefault(); zona.classList.add("encima"); }));
["dragleave", "drop"].forEach((t) => zona.addEventListener(t, (e) => { e.preventDefault(); zona.classList.remove("encima"); }));
zona.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) procesar(f); });
document.addEventListener("paste", (e) => {
  const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
  if (f && herramienta.dataset.estado === "inicio") procesar(f);
});
$("otra").addEventListener("click", () => mostrar("inicio"));
$("reintentar").addEventListener("click", () => mostrar("inicio"));
document.querySelectorAll(".pestana").forEach((b) => b.addEventListener("click", () => { metodo = b.dataset.metodo; pintar(); }));

async function comprimir(archivo) {
  // createImageBitmap respeta la orientación EXIF del celular; el canvas la "hornea" en el JPEG
  const bmp = await createImageBitmap(archivo, { imageOrientation: "from-image" });
  const escala = Math.min(1, LADO_MAX / Math.max(bmp.width, bmp.height));
  const lienzo = document.createElement("canvas");
  lienzo.width = Math.round(bmp.width * escala);
  lienzo.height = Math.round(bmp.height * escala);
  lienzo.getContext("2d").drawImage(bmp, 0, 0, lienzo.width, lienzo.height);
  bmp.close();
  return new Promise((ok, mal) => lienzo.toBlob((b) => (b ? ok(b) : mal(new Error("toBlob"))), "image/jpeg", 0.9));
}

async function procesar(archivo) {
  if (!archivo.type.startsWith("image/") && !/\.(heic|heif)$/i.test(archivo.name)) {
    return error("El archivo no es una imagen. Sube una foto JPG, PNG o WebP.");
  }
  if (archivo.size > LIMITE_MB * 1024 * 1024) {
    return error(`La foto pesa ${(archivo.size / 1048576).toFixed(1)} MB y el máximo es ${LIMITE_MB} MB. Tómala con menos resolución o recórtala.`);
  }
  let foto;
  try {
    foto = await comprimir(archivo);
  } catch {
    return error("Tu navegador no pudo abrir esta foto. Si es HEIC (iPhone), cámbiala a JPG o usa «Tomar una foto».");
  }
  $("vista-previa").src = URL.createObjectURL(foto);
  $("texto-cargando").textContent = "Contando monedas…";
  mostrar("analizando");
  const lento = setTimeout(() => { $("texto-cargando").textContent = "El servidor estaba dormido y está arrancando. Puede tardar hasta un minuto…"; }, 6000);
  const datos = new FormData();
  datos.append("foto", foto, "foto.jpg");
  try {
    const r = await fetch("/api/analizar", { method: "POST", body: datos, signal: AbortSignal.timeout(120000) });
    const cuerpo = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(cuerpo.detail || `El servidor respondió con el error ${r.status}.`);
    respuesta = cuerpo;
    metodo = "yolo";
    $("foto-resultado").src = "data:image/jpeg;base64," + cuerpo.imagen.jpeg_base64;
    pintar();
    mostrar("resultado");
  } catch (e) {
    const msg = e.name === "TimeoutError" ? "El servidor tardó demasiado en responder. Inténtalo otra vez en un momento."
      : e instanceof TypeError ? "No hay conexión con el servidor. Revisa tu internet e inténtalo otra vez."
      : e.message;
    error(msg);
  } finally {
    clearTimeout(lento);
    URL.revokeObjectURL($("vista-previa").src);
  }
}

function pintar() {
  const m = respuesta.metodos[metodo];
  document.querySelectorAll(".pestana").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.metodo === metodo)));

  const svg = $("marcas");
  svg.innerHTML = m.monedas.map(({ clase, caja: [x1, y1, x2, y2] }) => {
    const c = COLORES[clase];
    const ty = y1 > 24 ? y1 - 22 : y2;
    return `<g class="marca-moneda"><rect x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}" rx="4" stroke="${c}"/>`
      + `<rect x="${x1}" y="${ty}" width="${clase.length * 10 + 12}" height="22" rx="3" fill="${c}" stroke="${c}"/>`
      + `<text x="${x1 + 6}" y="${ty + 16}">${clase}</text></g>`;
  }).join("");

  $("total").textContent = reales(m.total_centavos);
  $("cantidad").textContent = m.cantidad === 1 ? "1 moneda" : `${m.cantidad} monedas`;
  $("desglose").innerHTML = Object.entries(m.por_denominacion).map(([k, n]) =>
    `<tr class="${n ? "" : "cero"}"><td><span class="punto" style="background:${COLORES[k]}"></span>${NOMBRES[k]}</td>`
    + `<td>${n}</td><td>${reales(n * VALOR[k])}</td></tr>`).join("");

  const otro = metodo === "yolo" ? "clasico" : "yolo";
  const nombreOtro = otro === "yolo" ? "YOLO" : "el método clásico";
  const t2 = respuesta.metodos[otro].total_centavos;
  const comp = $("comparacion");
  comp.classList.toggle("difiere", t2 !== m.total_centavos);
  comp.textContent = t2 === m.total_centavos
    ? `${nombreOtro[0].toUpperCase() + nombreOtro.slice(1)} da el mismo total.`
    : `${nombreOtro[0].toUpperCase() + nombreOtro.slice(1)} da ${reales(t2)}. Como no coinciden, revisa las marcas en la foto o cuenta a mano.`;
  $("avisos").innerHTML = respuesta.advertencias.map((a) => `<li>${a.replace(/</g, "&lt;")}</li>`).join("");
}

// ---- Cabecera: sombra solo al bajar, para que no corte el hero ------------------------------
const cabecera = document.querySelector(".cabecera");
addEventListener("scroll", () => cabecera.classList.toggle("con-sombra", scrollY > 4), { passive: true });

// ---- Moneda animada del hero ------------------------------------------------------------------
// Las mallas (vértices, triángulos, región y color de cada triángulo) vienen precalculadas en
// monedas.js, generadas por herramientas/generar_monedas.py a partir de las monedas de referencia.
// Aquí solo se dibujan y se anima el color de relleno: la geometría no cambia nunca.
const NS = "http://www.w3.org/2000/svg";
const REGIONES = ["aro", "campo", "relieve", "anillo", "filete", "franjas"];
const MONEDAS = {
  "5c": { nombre: "5 centavos", color: "bronce" },
  "10c": { nombre: "10 centavos", color: "dorado" },
  "25c": { nombre: "25 centavos", color: "dorado" },
  "50c": { nombre: "50 centavos", color: "bronce" },
  "1R": { nombre: "1 real", color: "dorado" },
};
const animationConfig = {
  interval: 300,               // ms entre ciclos
  transitionDuration: 770,     // ms que dura cada cambio de tono
  affectedPolygonRatio: 0.1,   // parte de los triángulos que cambia por ciclo: cada uno, en promedio, cada ~3 s
  maxLightnessVariation: 0.08, // variación máxima de luminosidad (OKLCH) respecto del color base
  enabled: !matchMedia("(prefers-reduced-motion: reduce)").matches,
};

// Color: sRGB <-> OKLab. Cambiar solo L (con a y b fijos) conserva el tono y el croma de OKLCH.
const aLineal = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const aSrgb = (c) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
function hexAOklab(hex) {
  const [r, g, b] = [1, 3, 5].map((i) => aLineal(parseInt(hex.slice(i, i + 2), 16) / 255));
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
}
function oklabAHex([L, a, b]) {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return "#" + [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s]
    .map((c) => Math.round(Math.min(1, Math.max(0, aSrgb(Math.max(0, c)))) * 255).toString(16).padStart(2, "0")).join("");
}
// Tonos permitidos de un color: él mismo y cuatro variaciones de luminosidad, siempre respecto del base
function tonosPermitidos(hex, max) {
  const [L, a, b] = hexAOklab(hex);
  return [hex, ...[-1, -0.5, 0.5, 1].map((k) => oklabAHex([Math.min(1, Math.max(0, L + k * max)), a, b]))];
}

// Dibuja una moneda dentro de un contenedor y anima sus triángulos. Devuelve { poligonos, destruir }.
// Capa base: todos los triángulos, quieta. Cada ciclo agrega encima una capa con solo los triángulos
// elegidos, ya en su color nuevo, y la hace aparecer animando su opacidad (lo compone la GPU sin
// repintar); al terminar, el color nuevo pasa a la base y la capa se va. Fundir de un color al otro con
// opacidad es lo mismo que interpolar el relleno, pero el navegador pinta cada triángulo una sola vez.
function crearMoneda(contenedor, den, config = animationConfig) {
  const { v, t, r, c, p } = MALLAS[den];
  const tonos = p.map((hex) => tonosPermitidos(hex, config.maxLightnessVariation));
  const capa = () => {
    const s = document.createElementNS(NS, "svg");
    s.setAttribute("viewBox", "0 0 600 600");
    s.setAttribute("aria-hidden", "true");
    return s;
  };
  const base = capa();
  const pintar = (el, col) => {
    el.setAttribute("fill", col);
    el.setAttribute("stroke", col);   // borde del mismo color: tapa la línea clara del antialias entre facetas
  };
  const poligonos = c.map((indice, i) => {
    const points = [t[3 * i], t[3 * i + 1], t[3 * i + 2]].map((k) => [v[2 * k], v[2 * k + 1]]);
    const el = document.createElementNS(NS, "polygon");
    el.setAttribute("points", points.join(" "));
    pintar(el, p[indice]);
    base.appendChild(el);
    return { id: `${den}-${i}`, points, region: REGIONES[r[i]], baseColor: p[indice], currentColor: p[indice],
      allowedColors: tonos[indice], animatable: true, el };
  });
  contenedor.replaceChildren(base);

  let visible = true;
  const observador = new IntersectionObserver(([e]) => { visible = e.isIntersecting; });
  observador.observe(contenedor);
  const animables = poligonos.filter((q) => q.animatable);
  const enCambio = new Set();
  const esperas = new Set();
  const ciclo = () => {
    if (!visible || document.hidden) return;
    const lote = [];
    const encima = capa();
    for (let n = Math.ceil(animables.length * config.affectedPolygonRatio); n > 0; n--) {
      const q = animables[Math.floor(Math.random() * animables.length)];
      if (enCambio.has(q)) continue;
      const opciones = q.allowedColors.filter((col) => col !== q.currentColor);
      q.currentColor = opciones[Math.floor(Math.random() * opciones.length)];
      const copia = q.el.cloneNode();
      pintar(copia, q.currentColor);
      encima.appendChild(copia);
      enCambio.add(q);
      lote.push(q);
    }
    contenedor.appendChild(encima);
    encima.animate({ opacity: [0, 1] }, { duration: config.transitionDuration, easing: "ease", fill: "forwards" });
    const espera = setTimeout(() => {                    // el lote terminó: color a la base, fuera la capa
      esperas.delete(espera);
      for (const q of lote) {
        pintar(q.el, q.currentColor);
        enCambio.delete(q);
      }
      encima.remove();
    }, config.transitionDuration);
    esperas.add(espera);
  };
  const reloj = config.enabled ? setInterval(ciclo, config.interval) : null;
  return {
    poligonos,
    destruir() {
      clearInterval(reloj);
      esperas.forEach(clearTimeout);
      observador.disconnect();
    },
  };
}

// Hero: una moneda a la vez; cambia sola cada 5 s salvo que la pausen o elijan una
const ORDEN = Object.keys(MONEDAS);
const svgMoneda = $("moneda");
const arte = $("arte");
const palabra = $("palabra");
const quieto = !animationConfig.enabled;
let moneda = null;
let actual = 0;

function dibujar(den) {
  moneda?.destruir();
  moneda = crearMoneda(svgMoneda, den);
  svgMoneda.setAttribute("aria-label", `Moneda de ${MONEDAS[den].nombre} dibujada con triángulos`);
  palabra.dataset.color = MONEDAS[den].color;
  document.querySelectorAll(".selector__moneda").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.den === den)));
}

function mostrarMoneda(i, conFundido) {
  actual = (i + ORDEN.length) % ORDEN.length;
  if (!conFundido || quieto) return dibujar(ORDEN[actual]);
  arte.classList.add("saliendo");
  setTimeout(() => { dibujar(ORDEN[actual]); arte.classList.remove("saliendo"); }, 450);
}

// El cambio automático se pausa con el mouse o el foco encima, fuera de pantalla o si eligen una moneda
let pausado = false, detenido = quieto, visible = true;
const hero = document.querySelector(".hero");
hero.addEventListener("pointerenter", () => { pausado = true; });
hero.addEventListener("pointerleave", () => { pausado = false; });
hero.addEventListener("focusin", () => { pausado = true; });
hero.addEventListener("focusout", () => { pausado = false; });
new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(hero);
document.querySelectorAll(".selector__moneda").forEach((b) => b.addEventListener("click", () => {
  detenido = true;
  mostrarMoneda(ORDEN.indexOf(b.dataset.den), true);
}));

dibujar(ORDEN[actual]);
setInterval(() => { if (!detenido && !pausado && visible && !document.hidden) mostrarMoneda(actual + 1, true); }, 5000);
