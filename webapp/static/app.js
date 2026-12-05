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
// Cada moneda es una malla de triángulos: los del fondo en tonos oscuros y los del relieve (número,
// texto, estrellas, franjas) en tonos claros, recortados con una máscara. Cada triángulo cambia de
// tono cada pocos segundos, con transición, y así la moneda titila como la figura de Splitwise.
const NS = "http://www.w3.org/2000/svg";
const C0 = 300, R_AFUERA = 292, R_CAMPO = 252, R_CENTRO = 172, LADO = 30;
const ORO = { aro: ["#ffd84a", "#f5c22c", "#e0a919", "#c98f0e"], campo: ["#7a5200", "#8a5f06", "#9a6c0c", "#6b4700"], relieve: ["#ffd84a", "#f5c62e", "#ffe27a", "#eab820"] };
const PLATA = { aro: ["#e3e6e9", "#cfd3d7", "#b4b9be", "#9aa0a6"], campo: ["#4b4f54", "#585c61", "#43474c", "#63676c"], relieve: ["#eceef0", "#d7dadd", "#f6f7f8", "#c8ccd0"] };
const MONEDAS = {
  "5c": { nombre: "5 centavos", numero: "5", texto: "CENTAVOS", estilo: "bandera", color: "bronce",
    aro: ["#f3a878", "#e48f5e", "#cd7146", "#b05a33"], campo: ["#8a3a1c", "#9b4524", "#a9502b", "#7a3217"], relieve: ["#f3a878", "#e99367", "#f7b88d", "#df8558"] },
  "10c": { nombre: "10 centavos", numero: "10", texto: "CENTAVOS", estilo: "bandera", color: "dorado", ...ORO },
  "25c": { nombre: "25 centavos", numero: "25", texto: "CENTAVOS", estilo: "franjas", color: "dorado",
    aro: ["#f6cf5f", "#e9b843", "#d29c2e", "#b98322"], campo: ["#7a4c10", "#8c5a17", "#6d420c", "#995f1a"], relieve: ["#f6cf5f", "#eabb45", "#fbdc80", "#e0aa36"] },
  "50c": { nombre: "50 centavos", numero: "50", texto: "CENTAVOS", estilo: "franjas", color: "bronce", ...PLATA },
  "1R": { nombre: "1 real", numero: "1", texto: "REAL", estilo: "franjas", color: "dorado", ...ORO, centro: PLATA },
};
const ORDEN = Object.keys(MONEDAS);
const svgMoneda = $("moneda");
const arte = $("arte");
const palabra = $("palabra");
const quieto = matchMedia("(prefers-reduced-motion: reduce)").matches;
let triangulos = [];   // { el, tonos }
let actual = 0;

const el = (tag, attrs = {}, hijos = []) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  hijos.forEach((h) => e.appendChild(h));
  return e;
};
const polar = (r, a) => [C0 + r * Math.cos(a), C0 + r * Math.sin(a)];
const poligono = (r, n = 36) => Array.from({ length: n }, (_, i) => polar(r, (2 * Math.PI * i) / n - Math.PI / 2).join(",")).join(" ");

function triangulo(p, tonos) {
  const t = { el: el("polygon", { points: p.map((q) => q.map((v) => v.toFixed(1)).join(",")).join(" ") }), tonos };
  pintarTriangulo(t);
  triangulos.push(t);
  return t.el;
}

function pintarTriangulo(t) {
  const c = t.tonos[Math.floor(Math.random() * t.tonos.length)];
  t.el.setAttribute("fill", c);
  t.el.setAttribute("stroke", c);
}

// Malla irregular: rejilla triangular con los vértices movidos al azar (los vecinos comparten vértice)
function malla(r, tonos) {
  const h = LADO * Math.sqrt(3) / 2;
  const filas = Math.ceil((2 * r) / h) + 1, cols = Math.ceil((2 * r) / LADO) + 2;
  const v = [];
  for (let j = 0; j <= filas; j++) {
    v.push([]);
    for (let k = 0; k <= cols; k++) {
      const x = C0 - r - LADO + k * LADO + (j % 2) * LADO / 2, y = C0 - r + j * h;
      v[j].push([x + (Math.random() - 0.5) * LADO * 0.45, y + (Math.random() - 0.5) * h * 0.45]);
    }
  }
  const g = el("g");
  for (let j = 0; j < filas; j++) {
    for (let k = 0; k < cols; k++) {
      const [a, b, c, d] = [v[j][k], v[j][k + 1], v[j + 1][k], v[j + 1][k + 1]];
      // las filas pares e impares están corridas medio lado: cambia la diagonal del cuadrilátero
      if (j % 2) g.append(triangulo([a, d, c], tonos), triangulo([a, b, d], tonos));
      else g.append(triangulo([a, b, c], tonos), triangulo([b, d, c], tonos));
    }
  }
  return g;
}

// Aro dentado: triángulos que apuntan hacia afuera (claros) y hacia adentro (oscuros)
function aro(tonos, n = 36) {
  const g = el("g");
  for (let i = 0; i < n; i++) {
    const a = (2 * Math.PI * i) / n - Math.PI / 2, b = (2 * Math.PI * (i + 1)) / n - Math.PI / 2, m = (a + b) / 2;
    g.appendChild(triangulo([polar(R_AFUERA, a), polar(R_AFUERA, b), polar(R_CAMPO, m)], tonos.slice(0, 2)));
    g.appendChild(triangulo([polar(R_CAMPO, m), polar(R_AFUERA, b), polar(R_CAMPO, m + (b - a))], tonos.slice(2)));
  }
  return g;
}

const estrella = (x, y, r) => el("polygon", { fill: "#fff", points: Array.from({ length: 10 }, (_, i) => {
  const rr = i % 2 ? r * 0.42 : r, a = (Math.PI * i) / 5 - Math.PI / 2;
  return `${(x + rr * Math.cos(a)).toFixed(1)},${(y + rr * Math.sin(a)).toFixed(1)}`;
}).join(" ") });
const trazo = (d, ancho) => el("path", { d, fill: "none", stroke: "#fff", "stroke-width": ancho, "stroke-linecap": "round" });
const texto = (t, x, y, size, extra = {}) => {
  const e = el("text", { x, y, "font-size": size, "font-family": "Montserrat, sans-serif", "font-weight": 700, "text-anchor": "middle", fill: "#fff", ...extra });
  e.textContent = t;
  return e;
};
function franjas(region, paso = 34, ancho = 15) {
  const g = el("g", { "clip-path": `url(#${region})` });
  for (let x = -300; x < 900; x += paso) g.appendChild(el("line", { x1: x, y1: 620, x2: x + 360, y2: -20, stroke: "#fff", "stroke-width": ancho }));
  return g;
}

// Diseño del relieve en blanco (máscara), en coordenadas de una moneda de 600 × 600
function relieve(m) {
  const g = el("g");
  const numeroGrande = m.numero.length > 1 ? 270 : 300;
  // el número lleva un contorno negro para separarse de las franjas, como en la moneda real
  const num = (x, y) => texto(m.numero, x, y, numeroGrande, { "font-style": "italic", stroke: "#000", "stroke-width": 16, "paint-order": "stroke", "letter-spacing": -14 });
  if (m.estilo === "bandera") {
    g.append(num(255, 345), estrella(445, 160, 30), estrella(392, 214, 24), estrella(486, 228, 20), estrella(428, 300, 22),
      trazo("M 300 418 Q 420 300 556 290", 26), trazo("M 342 430 Q 450 360 556 352", 20),
      texto(m.texto, 300, 458, 54, { "letter-spacing": 2 }),
      trazo("M 178 498 L 256 516 L 300 532 L 346 516 L 422 498", 22));
  } else {
    g.append(franjas("zona-franjas"), num(m.numero.length > 1 ? 285 : 260, 345), estrella(462, 168, 26), estrella(508, 236, 22), estrella(462, 300, 20),
      trazo("M 390 130 Q 560 260 478 520", 14), trazo("M 360 150 Q 520 280 452 500", 8),
      texto(m.texto, 300, 440, m.texto === "REAL" ? 86 : 54, { "letter-spacing": 2, stroke: "#000", "stroke-width": 10, "paint-order": "stroke" }),
      trazo("M 180 486 Q 280 446 370 474 T 500 464", 15), trazo("M 210 520 Q 300 488 380 510 T 480 504", 11));
  }
  return g;
}

function dibujar(den) {
  const m = MONEDAS[den];
  triangulos = [];
  const defs = el("defs", {}, [
    el("clipPath", { id: "campo" }, [el("polygon", { points: poligono(R_CAMPO) })]),
    el("clipPath", { id: "centro" }, [el("circle", { cx: C0, cy: C0, r: R_CENTRO })]),
    el("clipPath", { id: "zona-franjas" }, [el("path", { d: "M 40 150 L 330 40 L 335 300 L 250 580 L 40 470 Z" })]),
    el("clipPath", { id: "anillo" }, [el("path", { "clip-rule": "evenodd", d: `M ${C0 - R_CAMPO + 8} ${C0} a ${R_CAMPO - 8} ${R_CAMPO - 8} 0 1 0 ${2 * (R_CAMPO - 8)} 0 a ${R_CAMPO - 8} ${R_CAMPO - 8} 0 1 0 ${-2 * (R_CAMPO - 8)} 0 Z M ${C0 - R_CENTRO - 18} ${C0} a ${R_CENTRO + 18} ${R_CENTRO + 18} 0 1 0 ${2 * (R_CENTRO + 18)} 0 a ${R_CENTRO + 18} ${R_CENTRO + 18} 0 1 0 ${-2 * (R_CENTRO + 18)} 0 Z` })]),
  ]);
  const mascara = (id, contenido) => el("mask", { id, maskUnits: "userSpaceOnUse", x: 0, y: 0, width: 600, height: 600 },
    [el("rect", { width: 600, height: 600, fill: "#000" }), contenido]);
  const capas = [aro(m.aro), el("g", { "clip-path": "url(#campo)" }, [malla(R_CAMPO, m.campo)])];
  if (m.centro) {
    // 1 real: anillo dorado con franjas, filete dorado y centro plateado con el diseño reducido
    defs.append(mascara("relieve-aro", el("g", {}, [
      el("g", { "clip-path": "url(#anillo)" }, [franjas("anillo", 40, 16)]),
      el("circle", { cx: C0, cy: C0, r: R_CENTRO + 9, fill: "none", stroke: "#fff", "stroke-width": 7 })])),
    mascara("relieve", el("g", { transform: `translate(${C0} ${C0}) scale(0.62) translate(${-C0} ${-C0})` }, [relieve(m)])));
    capas.push(el("g", { mask: "url(#relieve-aro)" }, [malla(R_CAMPO, m.relieve)]),
      el("g", { "clip-path": "url(#centro)" }, [malla(R_CENTRO, m.centro.campo)]),
      el("g", { mask: "url(#relieve)", "clip-path": "url(#centro)" }, [malla(R_CENTRO, m.centro.relieve)]));
  } else {
    defs.append(mascara("relieve", relieve(m)));
    capas.push(el("g", { mask: "url(#relieve)", "clip-path": "url(#campo)" }, [malla(R_CAMPO, m.relieve)]));
  }
  svgMoneda.replaceChildren(defs, ...capas);
  svgMoneda.setAttribute("aria-label", `Moneda de ${m.nombre} dibujada con triángulos`);
  $("moneda-nombre").textContent = m.nombre;
  palabra.dataset.color = m.color;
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

document.fonts.load("700 1em Montserrat").catch(() => {}).then(() => {
  dibujar(ORDEN[actual]);
  if (quieto) return;
  setInterval(() => {                                   // cada triángulo cambia de tono, en promedio, cada ~3,5 s
    if (!visible || document.hidden) return;
    for (let n = Math.ceil(triangulos.length * 0.025); n > 0; n--) pintarTriangulo(triangulos[Math.floor(Math.random() * triangulos.length)]);
  }, 90);
  setInterval(() => { if (!detenido && !pausado && visible && !document.hidden) mostrarMoneda(actual + 1, true); }, 5000);
});
