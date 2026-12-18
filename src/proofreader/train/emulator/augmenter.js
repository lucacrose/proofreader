([newItems, is_empty_trade, backgrounds_count, config, options]) => {
    const opts = options || {};
    const oneSidedSide = opts.one_sided_side || null; // "outgoing" | "incoming" | null

    function generateRandomUsername() {
        const chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_";
        const length = Math.floor(Math.random() * (20 - 3 + 1)) + 3;

        let result = "";
        for (let i = 0; i < length; i++) {
            result += chars.charAt(Math.floor(Math.random() * chars.length));
        }
        return result;
    }

    function getRandomInt(min, max) {
        min = Math.ceil(min);
        max = Math.floor(max);
        return Math.floor(Math.random() * (max - min + 1)) + min;
    }

    function getRandomNumberEqualDigits(minDigits = 1, maxDigits = 5) {
        const digits = getRandomInt(minDigits, maxDigits);
        const min = digits === 1 ? 0 : Math.pow(10, digits - 1);
        const max = Math.pow(10, digits) - 1;
        return getRandomInt(min, max);
    }

    function getRandomColor(alphaMin = 0.3, alphaMax = 1) {
        const r = Math.floor(Math.random() * 256);
        const g = Math.floor(Math.random() * 256);
        const b = Math.floor(Math.random() * 256);
        const a = (Math.random() * (alphaMax - alphaMin) + alphaMin).toFixed(2);
        return `rgba(${r}, ${g}, ${b}, ${a})`;
    }

    function randomAlphanumericWithSpaces(min = 2, max = 48) {
        const chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
        const length = Math.floor(Math.random() * (max - min + 1)) + min;

        let result = chars[Math.floor(Math.random() * chars.length)];
        for (let i = 1; i < length; i++) {
            if (!config.name.double_spacing && result[result.length - 1] === " ") {
                result += chars[Math.floor(Math.random() * chars.length)];
            } else {
                result += Math.random() < config.name.space_chance
                    ? " "
                    : chars[Math.floor(Math.random() * chars.length)];
            }
        }
        return result;
    }

    if (backgrounds_count > 0 && Math.random() < config.background.chance) {
        const randomIndex = getRandomInt(0, backgrounds_count - 1);
        const randomBgUrl = `url('../backgrounds/background_${randomIndex}.jpg')`;
        const container = document.querySelector(".container-main");
        if (container) {
            container.style.backgroundImage = randomBgUrl;
            container.style.backgroundSize = "cover";
            container.style.backgroundPosition = "center";
            container.style.backgroundRepeat = "no-repeat";
        }
    }

    if (Math.random() < config.recolor.chance) {
        const content = document.querySelector(".content");
        if (content) {
            content.style.backgroundColor = getRandomColor(
                config.recolor.container_min_opacity,
                config.recolor.container_max_opacity
            );
            content.style.color = getRandomColor(
                config.recolor.text_min_opacity,
                config.recolor.text_max_opacity
            );
        }
    }

    const nameElements = document.querySelectorAll(".paired-name .element");
    if (nameElements[0]) nameElements[0].innerText = generateRandomUsername();
    if (nameElements[1]) nameElements[1].innerText = generateRandomUsername();

    // Optional chat-bar / scrollbar overlap simulation
    if (opts.expand_chat) {
        const chatContainer = document.querySelector(".chat-container");
        if (chatContainer) {
            chatContainer.classList.remove("collapsed");
            const chatMain = document.querySelector("#chat-main");
            if (chatMain) {
                chatMain.style.display = "block";
                chatMain.style.height = `${getRandomInt(180, 420)}px`;
            }
        }
    }

    const cards = document.querySelectorAll("div[trade-item-card]");
    cards.forEach((card, index) => {
        const isFirstSide = index < 4;
        const sideIndex = isFirstSide ? 0 : 1;
        const itemIndex = isFirstSide ? index : index - 4;
        const data = (newItems[sideIndex] || [])[itemIndex];
        const hideThumb = Math.random() < config.cards.thumbnail_hide_chance;
        const hideName = hideThumb ? false : (Math.random() < config.cards.name_hide_chance);

        if (data) {
            const itemId = typeof data === "object" ? data.id : "";
            const itemName = typeof data === "object" ? data.name : null;
            const imgPath = typeof data === "object" ? data.path : data;

            card.style.display = "";
            card.style.visibility = "visible";
            card.style.opacity = "1";
            card.setAttribute("data-item-id", String(itemId));
            card.setAttribute("data-side-index", String(sideIndex));
            card.setAttribute("data-thumb-hidden", hideThumb ? "1" : "0");
            card.setAttribute("data-name-hidden", hideName ? "1" : "0");

            const img = card.querySelector("img");
            if (img) img.src = imgPath;

            const priceLabel = card.querySelector(".text-robux");
            if (priceLabel) {
                priceLabel.innerText = getRandomNumberEqualDigits(1, 9).toLocaleString();
                const priceLine = priceLabel.closest(".item-card-price");
                if (
                    priceLine &&
                    Math.random() < config.cards.duplicate_price_line_chance &&
                    !priceLine.nextElementSibling?.classList.contains("item-card-price")
                ) {
                    const clone = priceLine.cloneNode(true);
                    const cloneValue = clone.querySelector(".text-robux");
                    if (cloneValue) {
                        cloneValue.innerText = getRandomNumberEqualDigits(1, 9).toLocaleString();
                    }
                    priceLine.parentElement.insertBefore(clone, priceLine.nextSibling);
                }
            }

            const nameLabel = card.querySelector(".item-card-name");
            if (nameLabel) {
                const displayName = itemName && itemName.length > 0
                    ? itemName
                    : randomAlphanumericWithSpaces();
                nameLabel.innerText = displayName;
                nameLabel.setAttribute("title", displayName);
                nameLabel.style.lineHeight = `${getRandomInt(
                    config.cards.line_height_min,
                    config.cards.line_height_max
                )}px`;
                nameLabel.style.display = hideName ? "none" : "";
            }

            const thumbContainer = card.querySelector(".item-card-thumb-container");
            if (thumbContainer) {
                thumbContainer.style.display = hideThumb ? "none" : "";
            }
        } else {
            card.style.display = "none";
            card.setAttribute("data-item-id", "");
        }
    });

    const robuxValues = [0, 0];
    const offerContainers = document.querySelectorAll(".trade-list-detail-offer");
    if (oneSidedSide === "outgoing" && offerContainers[1]) {
        offerContainers[1].style.display = "none";
    } else if (oneSidedSide === "incoming" && offerContainers[0]) {
        offerContainers[0].style.display = "none";
    }

    offerContainers.forEach((offer, sideIdx) => {
        const lines = [...offer.querySelectorAll(".robux-line")];
        const offeredLine = lines.find((line) =>
            line.textContent.toLowerCase().includes("robux offered")
        );
        const totalLine = lines.find((line) =>
            line.querySelector(".text-lead")?.textContent.replace(/:/g, "").trim() === "Total Value"
        );

        if (offeredLine) {
            const hideOffered =
                is_empty_trade ||
                (oneSidedSide === "outgoing" && sideIdx === 1) ||
                (oneSidedSide === "incoming" && sideIdx === 0) ||
                Math.random() < config.robux_lines.hide_chance;

            if (hideOffered) {
                offeredLine.style.display = "none";
                robuxValues[sideIdx] = 0;
            } else {
                offeredLine.style.display = "";
                const val = getRandomNumberEqualDigits(1, 7);
                const valEl = offeredLine.querySelector(".robux-line-value");
                if (valEl) valEl.textContent = val.toLocaleString();
                robuxValues[sideIdx] = val;
            }
        }

        if (totalLine) {
            const valEl = totalLine.querySelector(".robux-line-value");
            if (valEl) valEl.textContent = getRandomNumberEqualDigits(1, 9).toLocaleString();
        }
    });

    document.querySelectorAll(".limited-icon-container").forEach((container) => {
        const numberContainer = container.querySelector(".limited-number-container");
        const numberSpan = container.querySelector(".limited-number");
        if (!numberContainer || !numberSpan) return;
        const show = Math.random() < config.cards.display_serial_chance;
        numberContainer.style.display = show ? "" : "none";
        numberSpan.style.display = show ? "" : "none";
        if (show) {
            numberSpan.textContent = getRandomNumberEqualDigits(1, 7);
        }
    });

    document.querySelectorAll(".item-card-name, .item-card-price").forEach((el) => {
        const offsetLeft = Math.floor(
            getRandomInt(config.cards.left_offset_min, config.cards.left_offset_max)
        );
        const offsetTop = Math.floor(
            getRandomInt(config.cards.top_offset_min, config.cards.top_offset_max)
        );
        el.style.marginLeft = `${offsetLeft}px`;
        el.style.marginTop = `${offsetTop}px`;
    });

    const withColon = (text) =>
        Math.random() < config.robux_lines.colon_suffix_chance ? `${text}:` : text;

    offerContainers.forEach((offer) => {
        if (Math.random() > config.robux_lines.duplicate_line_chance) return;
        if (offer.querySelector(".robux-line.total-rap")) return;

        const robuxLines = [...offer.querySelectorAll(".robux-line")];
        const totalValueLine = robuxLines.find(
            (line) =>
                line.querySelector(".text-lead")?.textContent.replace(/:/g, "").trim() ===
                "Total Value"
        );
        if (!totalValueLine) return;

        const valueLabel = totalValueLine.querySelector(".text-lead");
        if (valueLabel) {
            valueLabel.textContent = withColon("Total Value");
        }

        const rapValue = [...offer.querySelectorAll(".item-card-price .text-robux")]
            .reduce((sum, el) => sum + Number(el.textContent.replace(/,/g, "")), 0)
            .toLocaleString();

        const rapLine = document.createElement("div");
        rapLine.className = "robux-line total-rap";
        rapLine.innerHTML = `
            <span class="text-lead">${withColon("Total RAP")}</span>
            <span class="robux-line-amount">
            <span class="icon-robux-16x16"></span>
            <span class="text-robux-lg robux-line-value">${rapValue}</span>
            </span>
        `;
        totalValueLine.parentElement.insertBefore(rapLine, totalValueLine);
    });

    if (is_empty_trade) {
        const headers = document.querySelectorAll("h3.trade-list-detail-offer-header");
        headers.forEach((header) => {
            const text = header.innerText.toLowerCase();
            if (text.includes("gave") || text.includes("received")) {
                header.style.display = "none";
            }
        });
    }

    return { robuxValues };
}
