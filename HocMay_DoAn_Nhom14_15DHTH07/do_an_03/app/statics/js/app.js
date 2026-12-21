// Điều hướng 6 màn hình + Màn hình 1 (lấy dữ liệu động từ API, không viết cứng).
const TEN_MUC = ["0: Không bệnh", "1: Mức 1", "2: Mức 2", "3: Mức 3", "4: Mức 4"];

async function goiApi(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error("Máy chủ trả về lỗi " + r.status);
  return r.json();
}

// Mỗi vùng có đúng 3 trạng thái nhìn thấy được: đang tải, thành công, lỗi (có nút thử lại).
async function taiVung(id, nap, ve) {
  const vung = document.getElementById(id);
  vung.innerHTML = '<p class="dang-tai">Đang tải...</p>';
  try {
    ve(vung, await nap());
  } catch (e) {
    vung.innerHTML = "";
    const hop = document.createElement("div");
    hop.className = "loi";
    hop.setAttribute("role", "alert");
    hop.textContent = "Không tải được dữ liệu (" + e.message + "). Kiểm tra máy chủ đang chạy. ";
    const nut = document.createElement("button");
    nut.textContent = "Thử lại";
    nut.onclick = () => taiVung(id, nap, ve);
    hop.appendChild(nut);
    vung.appendChild(hop);
  }
}

function veKiemKe(vung, [tho, sau]) {
  const o = [
    [tho.samples, "Số mẫu"], [tho.features, "Số đặc trưng gốc"],
    [tho.missing_values, "Ô khuyết (dữ liệu gốc)"], [sau.features, "Số cột sau one-hot"],
    [sau.missing_values, "Ô khuyết sau xử lý"],
  ];
  vung.innerHTML = "";
  const luoi = document.createElement("div");
  luoi.className = "luoi-so";
  for (const [so, ten] of o) {
    const d = document.createElement("div");
    d.className = "o-so";
    d.innerHTML = '<div class="so"></div><div class="ten"></div>';
    d.querySelector(".so").textContent = so;
    d.querySelector(".ten").textContent = ten;
    luoi.appendChild(d);
  }
  vung.appendChild(luoi);
}

// Biểu đồ cột vẽ tay bằng SVG: có tiêu đề, nhãn hai trục kèm đơn vị, số trên đầu cột.
function vePhanBo(vung, du_lieu) {
  const gia_tri = TEN_MUC.map((_, i) => Number(du_lieu[i] ?? du_lieu[String(i)] ?? 0));
  const tong = gia_tri.reduce((a, b) => a + b, 0);
  const W = 620, H = 330, trai = 60, duoi = 70, tren = 40;
  const cao = H - tren - duoi, rong = (W - trai - 20) / gia_tri.length;
  const max = Math.max(...gia_tri) * 1.15;
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Biểu đồ cột số mẫu theo mức bệnh");
  svg.style.maxWidth = "100%";
  const them = (ten, thuoc, chu) => {
    const e = document.createElementNS(ns, ten);
    for (const k in thuoc) e.setAttribute(k, thuoc[k]);
    if (chu !== undefined) e.textContent = chu;
    svg.appendChild(e);
  };
  them("text", { x: W / 2, y: 22, "text-anchor": "middle", "font-weight": "700" },
       "Số mẫu theo mức bệnh (tổng " + tong + " mẫu)");
  them("line", { x1: trai, y1: tren, x2: trai, y2: tren + cao, stroke: "#4a5560" });
  them("line", { x1: trai, y1: tren + cao, x2: W - 20, y2: tren + cao, stroke: "#4a5560" });
  gia_tri.forEach((v, i) => {
    const h = (v / max) * cao, x = trai + i * rong + rong * 0.15;
    them("rect", { x, y: tren + cao - h, width: rong * 0.7, height: h, fill: "#0b5cad" });
    them("text", { x: x + rong * 0.35, y: tren + cao - h - 6, "text-anchor": "middle" },
         v + " (" + (tong ? Math.round((v / tong) * 100) : 0) + "%)");
    them("text", { x: x + rong * 0.35, y: tren + cao + 18, "text-anchor": "middle", "font-size": "12" }, TEN_MUC[i]);
  });
  them("text", { x: W / 2, y: H - 14, "text-anchor": "middle", "font-size": "13" }, "Mức bệnh tim (nhãn num)");
  them("text", { transform: `translate(16 ${tren + cao / 2}) rotate(-90)`, "text-anchor": "middle", "font-size": "13" },
       "Số mẫu (mẫu)");
  vung.innerHTML = "";
  vung.appendChild(svg);
}

function veMau(vung, mau) {
  vung.innerHTML = "";
  const hop = document.createElement("div");
  hop.className = "cuon";
  const bang = document.createElement("table");
  const cot = Object.keys(mau[0]);
  const hang = (cells, la_dau) => {
    const tr = document.createElement("tr");
    for (const c of cells) {
      const o = document.createElement(la_dau ? "th" : "td");
      o.textContent = c;
      if (!la_dau && c === "?") { o.className = "thieu"; o.textContent = "? (thiếu)"; }
      tr.appendChild(o);
    }
    bang.appendChild(tr);
  };
  hang(cot, true);
  mau.forEach((m) => hang(cot.map((c) => m[c]), false));
  hop.appendChild(bang);
  vung.appendChild(hop);
}

function hienMan() {
  const ten = location.hash.slice(1) || "man-hinh-1";
  document.querySelectorAll(".man-hinh").forEach((s) => s.classList.toggle("hien", s.id === ten));
  document.querySelectorAll("#dieu-huong a").forEach((a) => {
    if (a.getAttribute("href") === "#" + ten) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
}
window.addEventListener("hashchange", hienMan);
hienMan();

taiVung("kiem-ke", () => Promise.all([goiApi("/du-lieu/thong-ke"), goiApi("/du-lieu/thong-ke-sau-xu-ly")]), veKiemKe);
taiVung("phan-bo", () => goiApi("/du-lieu/phan-bo-benh"), vePhanBo);
taiVung("mau", () => goiApi("/du-lieu/mau"), veMau);

// ===================== Màn hình 5: So sánh và kết quả =====================
const TEN_MH = { doan_pho_bien: "Đoán lớp phổ biến", cay_sklearn: "Cây quyết định (sklearn)", logistic: "Hồi quy logistic" };
const DO_DO = { nhi_phan: { khoa: "accuracy", ten: "Độ chính xác (accuracy, %)" }, "5_muc": { khoa: "f1_macro", ten: "F1 vĩ mô (macro-F1, %)" } };
const pc = (x, n = 1) => (x * 100).toFixed(n).replace(".", ",");
const HATCH = `<defs>
<pattern id="h0" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="8" height="8" fill="#9aa0a6"/><line x1="0" y1="0" x2="0" y2="8" stroke="#000" stroke-width="2"/></pattern>
<pattern id="h1" width="8" height="8" patternUnits="userSpaceOnUse"><rect width="8" height="8" fill="#0b5cad"/><circle cx="4" cy="4" r="1.6" fill="#fff"/></pattern>
<pattern id="h2" width="8" height="8" patternUnits="userSpaceOnUse"><rect width="8" height="8" fill="#b4500a"/><path d="M0 0L8 8M8 0L0 8" stroke="#fff" stroke-width="1.4"/></pattern></defs>`;
let du5 = null;
const sx = { cot: null, tang: false };

function taoSvg(W, H, nhan) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", nhan);
  svg.style.maxWidth = "100%";
  svg.insertAdjacentHTML("afterbegin", HATCH);
  const them = (ten, tt, chu) => {
    const e = document.createElementNS(ns, ten);
    for (const k in tt) e.setAttribute(k, tt[k]);
    if (chu !== undefined) e.textContent = chu;
    svg.appendChild(e);
    return e;
  };
  return { svg, them };
}

function veCotSaiSo(hang, dd, chinh) {
  const W = 640, H = 360, trai = 62, tren = 44, duoi = 76, cao = H - tren - duoi, rong = (W - trai - 20) / hang.length;
  const { svg, them } = taoSvg(W, H, "Biểu đồ cột có thanh sai số so sánh các mô hình");
  them("text", { x: W / 2, y: 24, "text-anchor": "middle", "font-weight": "700" }, "So sánh mô hình: trung bình ± độ lệch chuẩn");
  const y = (v) => tren + cao - (v / 100) * cao;
  for (const m of [0, 20, 40, 60, 80, 100]) {
    them("line", { x1: trai, x2: W - 20, y1: y(m), y2: y(m), stroke: "#c8d0d8" });
    them("text", { x: trai - 8, y: y(m) + 4, "text-anchor": "end", "font-size": "12" }, m);
  }
  them("line", { x1: trai, x2: trai, y1: tren, y2: tren + cao, stroke: "#4a5560" });
  hang.forEach((h, i) => {
    const tb = h[chinh] * 100, sd = h[chinh + "Sd"] * 100, x = trai + i * rong + rong * 0.2, w = rong * 0.6, c = x + w / 2;
    const idx = Object.keys(TEN_MH).indexOf(h.ma);
    them("rect", { x, y: y(tb), width: w, height: (tb / 100) * cao, fill: `url(#h${idx})`, stroke: "#000" });
    them("line", { x1: c, x2: c, y1: y(Math.min(tb + sd, 100)), y2: y(Math.max(tb - sd, 0)), stroke: "#000", "stroke-width": 2 });
    for (const v of [tb + sd, tb - sd]) them("line", { x1: c - 7, x2: c + 7, y1: y(Math.min(Math.max(v, 0), 100)), y2: y(Math.min(Math.max(v, 0), 100)), stroke: "#000", "stroke-width": 2 });
    them("text", { x: c, y: y(Math.min(tb + sd, 100)) - 8, "text-anchor": "middle", "font-size": "12" }, `${pc(h[chinh])} ± ${pc(h[chinh + "Sd"])}`);
    them("text", { x: c, y: tren + cao + 20, "text-anchor": "middle", "font-size": "12" }, h.ten);
  });
  them("text", { x: W / 2, y: H - 12, "text-anchor": "middle", "font-size": "13" }, "Mô hình đối chiếu");
  them("text", { transform: `translate(16 ${tren + cao / 2}) rotate(-90)`, "text-anchor": "middle", "font-size": "13" }, dd.ten);
  return svg;
}

function veDuongCongK(qk, dd, goc) {
  const W = 640, H = 340, trai = 62, tren = 44, duoi = 56, cao = H - tren - duoi, phai = W - 24;
  const { svg, them } = taoSvg(W, H, "Đường độ chính xác theo số chiều k có dải sai số");
  const khoa = dd.khoa + "_tb", sdk = dd.khoa + "_std";
  const ks = qk.map((r) => r.k), kmin = Math.min(...ks), kmax = Math.max(...ks);
  const lo = Math.floor(Math.min(...qk.map((r) => (r[khoa] - r[sdk]) * 100), goc * 100) / 10) * 10;
  const x = (k) => trai + ((k - kmin) / Math.max(kmax - kmin, 1)) * (phai - trai);
  const y = (v) => tren + cao - ((v - lo) / (100 - lo)) * cao;
  them("text", { x: W / 2, y: 24, "text-anchor": "middle", "font-weight": "700" }, "Kết quả của cây theo số chiều k (PCA)");
  for (let m = lo; m <= 100; m += 10) {
    them("line", { x1: trai, x2: phai, y1: y(m), y2: y(m), stroke: "#c8d0d8" });
    them("text", { x: trai - 8, y: y(m) + 4, "text-anchor": "end", "font-size": "12" }, m);
  }
  const tren_ = qk.map((r) => `${x(r.k)},${y((r[khoa] + r[sdk]) * 100)}`);
  const duoi_ = qk.map((r) => `${x(r.k)},${y((r[khoa] - r[sdk]) * 100)}`).reverse();
  them("polygon", { points: [...tren_, ...duoi_].join(" "), fill: "#0b5cad", "fill-opacity": "0.2" });
  them("polyline", { points: qk.map((r) => `${x(r.k)},${y(r[khoa] * 100)}`).join(" "), fill: "none", stroke: "#0b5cad", "stroke-width": 2.5 });
  qk.forEach((r) => {
    them("circle", { cx: x(r.k), cy: y(r[khoa] * 100), r: 4, fill: "#0b5cad" });
    them("text", { x: x(r.k), y: tren + cao + 18, "text-anchor": "middle", "font-size": "12" }, r.k);
  });
  them("line", { x1: trai, x2: phai, y1: y(goc * 100), y2: y(goc * 100), stroke: "#b4500a", "stroke-width": 2, "stroke-dasharray": "7 5" });
  them("text", { x: phai, y: y(goc * 100) - 6, "text-anchor": "end", "font-size": "12" }, "Cây trên 13 đặc trưng gốc (sklearn): " + pc(goc));
  them("text", { x: W / 2, y: H - 10, "text-anchor": "middle", "font-size": "13" }, "Số chiều giữ lại k (số thành phần chính)");
  them("text", { transform: `translate(16 ${tren + cao / 2}) rotate(-90)`, "text-anchor": "middle", "font-size": "13" }, dd.ten);
  return svg;
}

function bangKetQua(hang, chinh) {
  const cot = [["ten", "Mô hình"], ["acc", "Độ chính xác (%)" + (chinh === "acc" ? " · độ đo chính" : "")],
               ["f1", "F1 vĩ mô (%)" + (chinh === "f1" ? " · độ đo chính" : "")], ["n", "Số lần đo"]];
  const bang = document.createElement("table");
  const tr0 = document.createElement("tr");
  for (const [k, t] of cot) {
    const th = document.createElement("th");
    const nut = document.createElement("button");
    nut.className = "sx";
    nut.textContent = t + (sx.cot === k ? (sx.tang ? " ▲" : " ▼") : "");
    nut.onclick = () => { sx.tang = sx.cot === k ? !sx.tang : false; sx.cot = k; ve5(); };
    th.appendChild(nut);
    tr0.appendChild(th);
  }
  bang.appendChild(tr0);
  for (const h of hang) {
    const tr = document.createElement("tr");
    for (const c of [h.ten, `${pc(h.acc)} ± ${pc(h.accSd)}`, `${pc(h.f1)} ± ${pc(h.f1Sd)}`, h.n]) {
      const td = document.createElement("td");
      td.textContent = c;
      tr.appendChild(td);
    }
    bang.appendChild(tr);
  }
  const hop = document.createElement("div");
  hop.className = "cuon";
  hop.appendChild(bang);
  return hop;
}

function bangKiemDinh(rows, bai) {
  const hop = document.createElement("div");
  hop.className = "cuon";
  const bang = document.createElement("table");
  const dau = document.createElement("tr");
  for (const t of ["Cặp so sánh (A so với B)", "Chênh lệch A − B (điểm %)", "p (Wilcoxon ghép cặp)", "Kết luận"]) {
    const th = document.createElement("th"); th.textContent = t; dau.appendChild(th);
  }
  bang.appendChild(dau);
  for (const r of rows.filter((r) => r.bai_toan === bai)) {
    const p = r.p_wilcoxon;
    const o = [`${TEN_MH[r.mo_hinh_a]} so với ${TEN_MH[r.mo_hinh_b]}`, (r["chenh_lech_tb(a-b)"] * 100).toFixed(1).replace(".", ","),
      p === null ? "không tính được" : p < 0.001 ? "< 0,001" : p.toFixed(3).replace(".", ","),
      p === null ? "—" : p < 0.05 ? "Khác biệt có ý nghĩa (p < 0,05)" : "Chưa đủ bằng chứng"];
    const tr = document.createElement("tr");
    for (const c of o) { const td = document.createElement("td"); td.textContent = c; tr.appendChild(td); }
    bang.appendChild(tr);
  }
  hop.appendChild(bang);
  return hop;
}

function khoi(tieu_de, noi_dung) {
  const d = document.createElement("div");
  d.className = "khoi";
  const h = document.createElement("h4");
  h.textContent = tieu_de;
  d.append(h, noi_dung);
  return d;
}

function ve5() {
  if (!du5) return;
  const vung = document.getElementById("so-sanh");
  const bai = document.getElementById("chon-bai").value, dd = DO_DO[bai], chinh = dd.khoa === "accuracy" ? "acc" : "f1";
  const hang = du5.tom_tat.filter((r) => r.bai_toan === bai).map((r) => ({
    ma: r.mo_hinh, ten: TEN_MH[r.mo_hinh] || r.mo_hinh, acc: r.accuracy_tb, accSd: r.accuracy_std,
    f1: r.f1_macro_tb, f1Sd: r.f1_macro_std, n: r.so_lan_do }));
  if (sx.cot) hang.sort((a, b) => (a[sx.cot] > b[sx.cot] ? 1 : -1) * (sx.tang ? 1 : -1));
  vung.innerHTML = "";
  vung.appendChild(khoi("Bảng kết quả (trung bình ± độ lệch chuẩn)", bangKetQua(hang, chinh)));
  vung.appendChild(khoi("Biểu đồ so sánh", veCotSaiSo(hang, dd, chinh)));
  const nho = document.createElement("p");
  nho.className = "ghi-chu";
  nho.textContent = "Cột vân chéo: đoán lớp phổ biến; cột chấm: cây quyết định; cột lưới: hồi quy logistic. Thanh đen là ± 1 độ lệch chuẩn.";
  vung.appendChild(nho);
  const goc = hang.find((h) => h.ma === "cay_sklearn");
  const qk = (du5.quet_k || []).filter((r) => (!r.bai_toan || r.bai_toan === bai) && r[dd.khoa + "_tb"] !== undefined);
  if (qk.length && goc) vung.appendChild(khoi("Hiệu năng theo số chiều k", veDuongCongK(qk, dd, goc[chinh])));
  else {
    const t = document.createElement("p");
    t.className = "ghi-chu";
    t.textContent = "Chưa có results/quet_k.csv (kết quả quét số chiều k của PCA + cây), nên chưa vẽ được đường hiệu năng theo k.";
    vung.appendChild(khoi("Hiệu năng theo số chiều k", t));
  }
  vung.appendChild(khoi("Kiểm định ghép cặp giữa các mô hình", bangKiemDinh(du5.wilcoxon, bai)));
  const luu = document.createElement("p");
  luu.className = "ghi-chu";
  luu.textContent = "Lưu ý: 50 lần đo dùng chung dữ liệu nên không độc lập hoàn toàn, giá trị p hơi lạc quan.";
  vung.appendChild(luu);
}

function taiCsv() {
  if (!du5) return;
  const cot = ["bai_toan", "mo_hinh", "accuracy_tb", "accuracy_std", "f1_macro_tb", "f1_macro_std", "so_lan_do"];
  const dong = [cot.join(","), ...du5.tom_tat.map((r) => cot.map((c) => r[c]).join(","))];
  const url = URL.createObjectURL(new Blob(["\ufeff" + dong.join("\n")], { type: "text/csv;charset=utf-8" }));
  const a = document.createElement("a");
  a.href = url; a.download = "ket_qua_so_sanh.csv"; a.click();
  URL.revokeObjectURL(url);
}

document.getElementById("chon-bai").addEventListener("change", ve5);
document.getElementById("tai-csv").addEventListener("click", taiCsv);
taiVung("so-sanh", () => goiApi("/ket-qua"), (vung, d) => { du5 = d; ve5(); });

// ============================================
// MAN HINH 2: THU MO HINH DU DOAN BENH TIM
// ============================================

// Lay form nhap thong tin benh nhan
const formDuDoan = document.getElementById("form-du-doan");

// Lay vung hien thi ket qua
const ketQuaDuDoan = document.getElementById("ket-qua-du-doan");

// Kiem tra cac phan tu co ton tai hay khong
if (formDuDoan && ketQuaDuDoan) {

    // Lang nghe su kien nhan nut Du doan
    formDuDoan.addEventListener("submit", async function (event) {

        // Ngan trinh duyet tai lai trang
        event.preventDefault();

        // Lay nut submit
        const nutDuDoan = formDuDoan.querySelector(
            'button[type="submit"]'
        );

        // Lay toan bo gia tri trong form
        const formData = new FormData(formDuDoan);

        // Tao object chua thong tin benh nhan
        const data = {};

        // Chuyen du lieu tu form sang JSON
        for (const [key, value] of formData.entries()) {

            data[key] = Number(value);

        }

        // Vo hieu hoa nut trong luc du doan
        nutDuDoan.disabled = true;

        // Thong bao trang thai
        ketQuaDuDoan.textContent = "Đang dự đoán...";

        try {

            // Gui du lieu den FastAPI
            const response = await fetch("/predict/predict", {

                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify(data)

            });

            // Kiem tra loi API
            if (!response.ok) {

                throw new Error(
                    "API trả về lỗi " + response.status
                );

            }

            // Nhan ket qua JSON
            const result = await response.json();

            // Hien thi ket qua
            ketQuaDuDoan.textContent =
                "Nhãn dự đoán: " + result.prediction +
                " | " + result.message;

        } catch (error) {

            ketQuaDuDoan.textContent =
                "Không thể dự đoán: " + error.message;

        } finally {

            // Cho phep nhan nut lai
            nutDuDoan.disabled = false;

        }

    });

}

// ==========================================
// MAN HINH 3: HUAN LUYEN DECISION TREE
// ==========================================

const formHuanLuyen = document.getElementById("form-huan-luyen");

const ketQuaHuanLuyen = document.getElementById(
    "ket-qua-huan-luyen"
);

const chonPCA = document.getElementById("train-pca");

const nhomK = document.getElementById("train-k-group");


if (formHuanLuyen && ketQuaHuanLuyen && chonPCA && nhomK) {

    // Hien thi truong k khi bat PCA
    function capNhatTruongPCA() {

        nhomK.style.display =
            chonPCA.value === "true" ? "block" : "none";

    }

    chonPCA.addEventListener(
        "change",
        capNhatTruongPCA
    );

    capNhatTruongPCA();


    // Xu ly khi nhan nut huan luyen
    formHuanLuyen.addEventListener(
        "submit",
        async function (event) {

            event.preventDefault();

            const nut = formHuanLuyen.querySelector(
                'button[type="submit"]'
            );

            // Lay tham so tu HTML
            const data = {

                max_depth: Number(
                    document.getElementById("train-depth").value
                ),

                min_samples_split: Number(
                    document.getElementById("train-min-split").value
                ),

                use_pca: chonPCA.value === "true",

                n_components: Number(
                    document.getElementById("train-k").value
                )

            };

            nut.disabled = true;

            ketQuaHuanLuyen.textContent =
                "Đang huấn luyện mô hình...";

            try {

                const response = await fetch(
                    "/train/train-config",
                    {
                        method: "POST",

                        headers: {
                            "Content-Type": "application/json"
                        },

                        body: JSON.stringify(data)
                    }
                );

                if (!response.ok) {

                    throw new Error(
                        "API trả về lỗi " + response.status
                    );

                }

                const result = await response.json();

                ketQuaHuanLuyen.innerHTML = "";


                // ==================================
                // HIEN THI CAU HINH
                // ==================================

                const configInfo = document.createElement("p");

                configInfo.textContent =
                    "Cấu hình: Depth = " +
                    result.config.max_depth +
                    " | Min Split = " +
                    result.config.min_samples_split +
                    " | PCA = " +
                    (result.config.use_pca ? "Có" : "Không") +
                    (
                        result.config.use_pca
                            ? " | k = " + result.config.n_components
                            : ""
                    );

                ketQuaHuanLuyen.appendChild(configInfo);


                // ==================================
                // HIEN THI ACCURACY VA F1
                // ==================================

                const metrics = document.createElement("div");

                metrics.className = "train-metrics";


                const accuracy = document.createElement("div");

                accuracy.className = "train-metric";

                accuracy.innerHTML = `
                    <strong>
                        ${(result.accuracy * 100).toFixed(2)}%
                    </strong>
                    <span>Accuracy</span>
                `;


                const f1 = document.createElement("div");

                f1.className = "train-metric";

                f1.innerHTML = `
                    <strong>
                        ${(result.f1_score * 100).toFixed(2)}%
                    </strong>
                    <span>F1 Weighted</span>
                `;


                metrics.appendChild(accuracy);

                metrics.appendChild(f1);

                ketQuaHuanLuyen.appendChild(metrics);


                // ==================================
                // SO DAC TRUNG
                // ==================================

                const info = document.createElement("p");

                info.textContent =
                    "Số đặc trưng: " +
                    result.original_features +
                    " → " +
                    result.features_after_pca;

                ketQuaHuanLuyen.appendChild(info);


                // ==================================
                // CONFUSION MATRIX
                // ==================================

                const title = document.createElement("h4");

                title.textContent = "Ma trận nhầm lẫn";

                ketQuaHuanLuyen.appendChild(title);


                const table = document.createElement("table");

                table.className = "train-matrix";


                // Tieu de cot
                const header = document.createElement("tr");

                const corner = document.createElement("th");

                corner.textContent = "Thực tế / Dự đoán";

                header.appendChild(corner);

                for (let i = 0; i < 5; i++) {

                    const th = document.createElement("th");

                    th.textContent = i;

                    header.appendChild(th);

                }

                table.appendChild(header);


                // Du lieu ma tran
                result.confusion_matrix.forEach((row, i) => {

                    const tr = document.createElement("tr");

                    const th = document.createElement("th");

                    th.textContent = i;

                    tr.appendChild(th);

                    row.forEach((value, j) => {

                        const td = document.createElement("td");

                        td.textContent = value;

                        // Danh dau cac o du doan dung
                        if (i === j) {
                            td.style.backgroundColor = "#dcfce7";
                            td.style.fontWeight = "700";
                        }

                        tr.appendChild(td);

                    });

                    table.appendChild(tr);

                });

                ketQuaHuanLuyen.appendChild(table);


            } catch (error) {

                ketQuaHuanLuyen.textContent =
                    "Không thể huấn luyện: " + error.message;

            } finally {

                nut.disabled = false;

            }

        }
    );

}

// ==========================================
// MAN HINH 4: PCA
// ==========================================

const pcaSlider = document.getElementById("pca-slider");
const pcaKValue = document.getElementById("pca-k-value");
const pcaDimensions = document.getElementById("pca-dimensions");
const pcaVariance = document.getElementById("pca-variance");
const pcaProgressBar = document.getElementById("pca-progress-bar");
const pcaMessage = document.getElementById("pca-message");

const pcaBestK = document.getElementById("pca-best-k");
const pcaBestVariance = document.getElementById("pca-best-variance");

if (pcaSlider) {

    let requestId = 0;

    async function capNhatPCA() {

        const k = Number(pcaSlider.value);

        pcaKValue.textContent = k;
        pcaDimensions.textContent = k;

        pcaMessage.textContent = "Đang tính PCA...";

        const currentRequest = ++requestId;

        try {

            const response = await fetch(`/pca/k/${k}`);

            if (!response.ok) {
                throw new Error(`API trả về lỗi ${response.status}`);
            }

            const result = await response.json();

            // Bo qua ket qua cu khi keo slider nhanh
            if (currentRequest !== requestId) {
                return;
            }

            const variance = Number(result.variance);

            pcaVariance.textContent =
                variance.toFixed(2) + "%";

            pcaProgressBar.style.width =
                Math.min(100, Math.max(0, variance)) + "%";

            pcaMessage.textContent =
                `PCA với k = ${k} giữ lại ${variance.toFixed(2)}% phương sai.`;

        } catch (error) {

            if (currentRequest !== requestId) {
                return;
            }

            pcaVariance.textContent = "Lỗi";

            pcaMessage.textContent =
                "Không thể tải dữ liệu PCA: " + error.message;

        }

    }

    pcaSlider.addEventListener("input", capNhatPCA);

    // Tai ket qua ban dau
    capNhatPCA();

    // Lay Best K tu API
    fetch("/pca/best-k")
        .then(response => {
            if (!response.ok) {
                throw new Error("API trả về lỗi " + response.status);
            }

            return response.json();
        })
        .then(result => {

            pcaBestK.textContent = result.best_k;

            pcaBestVariance.textContent =
                `Giữ lại ${Number(result.variance).toFixed(2)}% phương sai.`;

        })
        .catch(error => {

            pcaBestK.textContent = "Không tải được";

            pcaBestVariance.textContent = error.message;

        });

}
// ==========================================
// MAN HINH 4: BIEU DO PHUONG SAI TICH LUY
// ==========================================

async function veBieuDoPCA() {

    const vung = document.getElementById("pca-chart");

    if (!vung) return;

    vung.textContent = "Đang tải biểu đồ PCA...";

    try {

        const data = [];

        // Lay du lieu tu API PCA
        for (let k = 2; k <= 22; k++) {

            const response = await fetch(`/pca/k/${k}`);

            if (!response.ok) {
                throw new Error(
                    `Không lấy được dữ liệu PCA tại k=${k}`
                );
            }

            const result = await response.json();

            data.push({
                k: k,
                variance: Number(result.variance)
            });
        }

        // Kich thuoc SVG
        const W = 700;
        const H = 370;

        const left = 70;
        const right = 35;
        const top = 35;
        const bottom = 65;

        const width = W - left - right;
        const height = H - top - bottom;

        const ns = "http://www.w3.org/2000/svg";

        const svg = document.createElementNS(ns, "svg");

        svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
        svg.setAttribute("role", "img");
        svg.setAttribute(
            "aria-label",
            "Biểu đồ phương sai tích lũy PCA"
        );

        // Ham tao phan tu SVG
        function them(tag, attrs, text) {

            const element = document.createElementNS(ns, tag);

            for (const key in attrs) {
                element.setAttribute(key, attrs[key]);
            }

            if (text !== undefined) {
                element.textContent = text;
            }

            svg.appendChild(element);

            return element;
        }

        // Ham chuyen k thanh toa do X
        const x = k =>
            left + ((k - 2) / 20) * width;

        // Ham chuyen variance thanh toa do Y
        const y = variance =>
            top + height - (variance / 100) * height;

        // Ve duong luoi va nhan truc Y
        for (const value of [0, 25, 50, 75, 100]) {

            them("line", {
                x1: left,
                y1: y(value),
                x2: left + width,
                y2: y(value),
                stroke: "#e2e8f0"
            });

            them("text", {
                x: left - 12,
                y: y(value) + 4,
                "text-anchor": "end",
                "font-size": 12
            }, `${value}%`);
        }

        // Ve truc toa do
        them("line", {
            x1: left,
            y1: top,
            x2: left,
            y2: top + height,
            stroke: "#475569",
            "stroke-width": 1.5
        });

        them("line", {
            x1: left,
            y1: top + height,
            x2: left + width,
            y2: top + height,
            stroke: "#475569",
            "stroke-width": 1.5
        });

        // Duong nguong 95%
        them("line", {
            x1: left,
            y1: y(95),
            x2: left + width,
            y2: y(95),
            stroke: "#dc2626",
            "stroke-width": 2,
            "stroke-dasharray": "7 5"
        });

        them("text", {
            x: left + width - 5,
            y: y(95) - 9,
            "text-anchor": "end",
            fill: "#dc2626",
            "font-size": 13
        }, "Ngưỡng 95%");

        // Ve duong PCA
        const points = data.map(item =>
            `${x(item.k)},${y(item.variance)}`
        ).join(" ");

        them("polyline", {
            points: points,
            fill: "none",
            stroke: "#0b5cad",
            "stroke-width": 3,
            "stroke-linejoin": "round"
        });

        // Ve cac diem tren duong
        data.forEach(item => {

            const isBestK = item.k === 16;

            them("circle", {
                cx: x(item.k),
                cy: y(item.variance),
                r: isBestK ? 7 : 4,
                fill: isBestK ? "#059669" : "#0b5cad",
                stroke: isBestK ? "#ffffff" : "none",
                "stroke-width": 2
            });

        });

        // Danh dau Best K
        const best = data.find(item => item.k === 16);

        if (best) {

            them("text", {
                x: x(best.k),
                y: y(best.variance) - 15,
                "text-anchor": "middle",
                fill: "#059669",
                "font-size": 13,
                "font-weight": "bold"
            }, `Best K = 16 (${best.variance.toFixed(2)}%)`);
        }

        // Nhan truc X
        [2, 5, 10, 15, 16, 20, 22].forEach(k => {

            them("text", {
                x: x(k),
                y: top + height + 22,
                "text-anchor": "middle",
                "font-size": 12
            }, String(k));
        });

        // Ten truc X
        them("text", {
            x: W / 2,
            y: H - 12,
            "text-anchor": "middle",
            "font-size": 14
        }, "Số thành phần chính (k)");

        // Ten truc Y
        them("text", {
            transform: `translate(18 ${top + height / 2}) rotate(-90)`,
            "text-anchor": "middle",
            "font-size": 14
        }, "Phương sai tích lũy (%)");

        // Hien thi SVG
        vung.innerHTML = "";
        vung.appendChild(svg);

    } catch (error) {

        vung.textContent =
            "Không thể tải biểu đồ PCA: " + error.message;

    }
}

// Ve bieu do khi trang duoc tai
if (document.getElementById("pca-chart")) {
    veBieuDoPCA();
}

// ==========================================
// MAN HINH 6: HAI CAY QUYET DINH
// ==========================================

// Tao mot nut cay
function taoNodeTree(node) {

    const container = document.createElement("div");

    container.className = "tree-node-wrapper";

    const box = document.createElement("div");

    // Neu la node la
    if (node.type === "leaf") {

        box.className = "tree-node tree-leaf";

        box.textContent =
            "Dự đoán: " + node.prediction;

        container.appendChild(box);

        return container;
    }

    // Neu la node quyet dinh
    box.className = "tree-node tree-decision";

    box.textContent =
        node.feature + " ≤ " +
        Number(node.threshold).toFixed(4);

    container.appendChild(box);

    // Tao hai nhanh
    const children = document.createElement("div");

    children.className = "tree-children";

    // Nhanh trai
    const left = document.createElement("div");

    left.className = "tree-branch";

    const leftLabel = document.createElement("span");

    leftLabel.className = "tree-branch-label";

    leftLabel.textContent = "Đúng (≤)";

    left.appendChild(leftLabel);

    left.appendChild(
        taoNodeTree(node.left)
    );

    // Nhanh phai
    const right = document.createElement("div");

    right.className = "tree-branch";

    const rightLabel = document.createElement("span");

    rightLabel.className = "tree-branch-label";

    rightLabel.textContent = "Sai (>)";

    right.appendChild(rightLabel);

    right.appendChild(
        taoNodeTree(node.right)
    );

    children.appendChild(left);

    children.appendChild(right);

    container.appendChild(children);

    return container;
}


// Goi API va hien thi hai cay
async function taiHaiCay() {

    const original = document.getElementById("tree-original");

    const pca = document.getElementById("tree-pca");

    if (!original || !pca) return;

    original.textContent = "Đang tải cây...";
    pca.textContent = "Đang tải cây PCA...";

    try {

        const response = await fetch("/tree/hai-cay");

        if (!response.ok) {
            throw new Error(
                "API trả về lỗi " + response.status
            );
        }

        const data = await response.json();

        original.innerHTML = "";
        pca.innerHTML = "";

        original.appendChild(
            taoNodeTree(data.original)
        );

        pca.appendChild(
            taoNodeTree(data.pca)
        );

    } catch (error) {

        original.textContent =
            "Không thể tải cây: " + error.message;

        pca.textContent =
            "Không thể tải cây PCA: " + error.message;

    }

}


// Tai hai cay khi trang duoc mo
if (document.getElementById("tree-original")) {
    taiHaiCay();
}