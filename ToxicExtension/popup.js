// popup.js - PHIÊN BẢN FEEDBACK
chrome.tabs.query({active: true, currentWindow: true}, function(tabs) {
    chrome.scripting.executeScript({
        target: {tabId: tabs[0].id},
        function: () => window.getSelection().toString()
    }, (results) => {
        if (results && results[0] && results[0].result) {
            document.getElementById("inputText").value = results[0].result;
        }
    });
});

let currentPrediction = ""; // Lưu kết quả hiện tại để báo cáo

document.getElementById("btnCheck").addEventListener("click", async () => {
    const text = document.getElementById("inputText").value;
    const resultDiv = document.getElementById("result");
    const feedbackArea = document.getElementById("feedbackArea");
    const btnReport = document.getElementById("btnReport");
    
    if (!text.trim()) return;

    resultDiv.innerHTML = "⏳ Đang phân tích...";
    resultDiv.className = "";
    feedbackArea.style.display = "none"; // Ẩn nút báo cáo cũ đi
    btnReport.innerHTML = "Báo cáo cho Admin";
    btnReport.className = "link-report"; // Reset giao diện nút
    
    try {
        const response = await fetch("http://127.0.0.1:8000/predict", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({text: text})
        });
        
        const data = await response.json();
        currentPrediction = data.result; // Lưu lại kết quả (TOXIC/CLEAN)

        if (data.result === "TOXIC") {
            let badWordsHtml = "";
            if (data.keywords && data.keywords.length > 0) {
                badWordsHtml = `<br><span style="font-size:12px; color:#333;">⚠️ Từ cấm: ${data.keywords.join(", ")}</span>`;
            }
            resultDiv.innerHTML = `❌ ĐỘC HẠI (${data.confidence}%)${badWordsHtml}`;
            resultDiv.className = "toxic";
        } else {
            resultDiv.innerHTML = `✅ AN TOÀN (${data.confidence}%)`;
            resultDiv.className = "clean";
        }
        
        // Hiện nút báo cáo sai sau khi có kết quả
        feedbackArea.style.display = "block";

    } catch (error) {
        resultDiv.innerHTML = "❌ Lỗi kết nối Server!";
    }
});

// Xử lý sự kiện bấm nút Báo cáo
document.getElementById("btnReport").addEventListener("click", async () => {
    const text = document.getElementById("inputText").value;
    const btnReport = document.getElementById("btnReport");
    
    btnReport.innerHTML = "Đang gửi...";
    
    try {
        await fetch("http://127.0.0.1:8000/feedback", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({
                text: text,
                prediction: currentPrediction // Gửi kết quả sai về để Admin biết
            })
        });
        
        btnReport.innerHTML = "✅ Đã gửi báo cáo! Cảm ơn bạn.";
        btnReport.className = "thank-you";
    } catch (error) {
        btnReport.innerHTML = "❌ Lỗi gửi báo cáo.";
    }
});