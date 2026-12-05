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
// texto, estrellas, franjas) en tonos claros, recortados con el relieve de la moneda de referencia. Cada triángulo cambia de
// tono cada pocos segundos, con transición, y así la moneda titila como la figura de Splitwise.
const NS = "http://www.w3.org/2000/svg";
const C0 = 300, R_AFUERA = 292;
// Lados del contorno y radio del campo. Solo el 1 real tiene el borde grueso; las demás, uno delgado.
// El relieve (número, texto, estrellas, bandas, franjas) y los tonos vienen de relieves.js.
const MONEDAS = {
  "5c": { nombre: "5 centavos", color: "bronce", lados: 14, campo: 270 },
  "10c": { nombre: "10 centavos", color: "dorado", lados: 14, campo: 270 },
  "25c": { nombre: "25 centavos", color: "dorado", lados: 22, campo: 270 },
  "50c": { nombre: "50 centavos", color: "bronce", lados: 22, campo: 270 },
  "1R": { nombre: "1 real", color: "dorado", lados: 30, campo: 250, centro: 198 },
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
const angulo = (i, n) => -Math.PI / 2 + (Math.PI * (2 * i + 1)) / n;   // vértice i de un polígono con un lado plano arriba
const puntos = (ps) => ps.map((p) => p.map((v) => v.toFixed(1)).join(",")).join(" ");
const poligono = (r, n, fase = 0) => puntos(Array.from({ length: n }, (_, i) => polar(r, angulo(i + fase, n))));
const recortado = (id, hijo) => el("g", { "clip-path": `url(#${id})` }, [hijo]);

function triangulo(p, tonos) {
  const t = { el: el("polygon", { points: puntos(p) }), tonos };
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
function malla(r, tonos, lado) {
  const h = lado * Math.sqrt(3) / 2;
  const filas = Math.ceil((2 * r) / h) + 1, cols = Math.ceil((2 * r) / lado) + 2;
  const v = [];
  for (let j = 0; j <= filas; j++) {
    v.push([]);
    for (let k = 0; k <= cols; k++) {
      const x = C0 - r - lado + k * lado + (j % 2) * lado / 2, y = C0 - r + j * h;
      v[j].push([x + (Math.random() - 0.5) * lado * 0.45, y + (Math.random() - 0.5) * h * 0.45]);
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

// Contorno irregular: cada vértice se corre un poco, para que el borde se vea hecho de triángulos y no un círculo
function contorno(n, rCampo) {
  const azar = (a) => (Math.random() - 0.5) * a;
  return {
    afuera: Array.from({ length: n }, (_, i) => polar(R_AFUERA - Math.random() * 6, angulo(i + azar(0.35), n))),
    adentro: Array.from({ length: n }, (_, i) => polar(rCampo + azar(8), angulo(i + 0.5 + azar(0.35), n))),
  };
}

// Aro facetado: por cada lado del contorno, un triángulo claro hacia afuera y uno oscuro hacia adentro
function aro({ afuera, adentro }, tonos) {
  const g = el("g"), oscuros = tonos.slice(0, 3), claros = tonos.slice(3), n = afuera.length;
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    g.append(triangulo([afuera[i], afuera[j], adentro[i]], claros), triangulo([adentro[i], afuera[j], adentro[j]], oscuros));
  }
  return g;
}

// 1 real: franjas diagonales (paralelogramos) en los tramos del aro dorado donde las tiene la referencia
function franjasDelAro(r0, r1) {
  let d = "";
  for (let x = -300; x < 900; x += 17) d += `M${x} 620L${x + 6} 620L${x + 366} -20L${x + 360} -20Z`;
  const tramo = (g0, g1) => {   // sector de anillo entre dos ángulos (grados, 0 = derecha, sentido horario)
    const arco = (r, a, b) => Array.from({ length: 13 }, (_, i) => polar(r, ((a + ((b - a) * i) / 12) * Math.PI) / 180));
    return el("polygon", { points: puntos([...arco(r1, g0, g1), ...arco(r0, g1, g0)]) });
  };
  return [el("clipPath", { id: "rayas" }, [el("path", { d })]), el("clipPath", { id: "tramos" }, [tramo(180, 282), tramo(22, 140)])];
}

function dibujar(den) {
  const m = MONEDAS[den], r = RELIEVES[den];
  triangulos = [];
  const borde = contorno(m.lados, m.campo);
  const defs = el("defs", {}, [
    el("clipPath", { id: "campo" }, [el("polygon", { points: puntos(borde.adentro) })]),
    el("clipPath", { id: "relieve" }, [el("path", { d: r.relieve, "clip-rule": "evenodd" })]),
  ]);
  const capas = [aro(borde, r.tonos_aro)];
  if (m.centro) {
    defs.append(el("clipPath", { id: "centro" }, [el("polygon", { points: poligono(m.centro, 40, 0.5) })]), ...franjasDelAro(m.centro + 8, m.campo + 6));
    capas.push(recortado("campo", malla(m.campo, r.tonos_aro_franjas, 30)),
      recortado("campo", recortado("tramos", recortado("rayas", malla(m.campo, r.tonos_fondo_aro_franjas, 30)))),
      recortado("centro", malla(m.centro, r.tonos_fondo_relieve, 40)),
      recortado("centro", recortado("relieve", malla(m.centro, r.tonos_relieve, 22))));
  } else {
    capas.push(recortado("campo", malla(m.campo, r.tonos_fondo_relieve, 46)),
      recortado("campo", recortado("relieve", malla(m.campo, r.tonos_relieve, 26))));
  }
  svgMoneda.replaceChildren(defs, ...capas);
  svgMoneda.setAttribute("aria-label", `Moneda de ${m.nombre} dibujada con triángulos`);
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

dibujar(ORDEN[actual]);
if (!quieto) {
  setInterval(() => {                                   // cada triángulo cambia de tono, en promedio, cada ~3 s
    if (!visible || document.hidden) return;
    for (let n = Math.ceil(triangulos.length * 0.025); n > 0; n--) pintarTriangulo(triangulos[Math.floor(Math.random() * triangulos.length)]);
  }, 77);
  setInterval(() => { if (!detenido && !pausado && visible && !document.hidden) mostrarMoneda(actual + 1, true); }, 5000);
}
