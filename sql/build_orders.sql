WITH typed_items AS (
    SELECT
        order_id,
        seller_id,
        product_id,
        CAST(price AS DECIMAL(12, 2)) AS price,
        CAST(freight_value AS DECIMAL(12, 2)) AS freight,
        ROW_NUMBER() OVER (
            PARTITION BY order_id ORDER BY CAST(order_item_id AS INTEGER), seller_id, product_id
        ) AS item_rank
    FROM order_items
),
item_totals AS (
    SELECT
        order_id,
        COUNT(*) AS item_count,
        SUM(price) AS item_value_brl,
        SUM(freight) AS freight_brl,
        COUNT(DISTINCT seller_id) AS seller_count,
        MAX(seller_id) FILTER (WHERE item_rank = 1) AS primary_seller,
        MAX(product_id) FILTER (WHERE item_rank = 1) AS primary_product
    FROM typed_items
    GROUP BY order_id
),
delivered_orders AS (
    SELECT
        order_id,
        customer_id,
        CAST(order_purchase_timestamp AS TIMESTAMP) AS purchase_timestamp,
        CAST(order_delivered_customer_date AS TIMESTAMP) AS actual_delivery_timestamp,
        CAST(order_estimated_delivery_date AS TIMESTAMP) AS estimated_delivery_timestamp
    FROM orders
    WHERE order_status = 'delivered'
)
SELECT
    d.order_id,
    d.purchase_timestamp,
    c.customer_state,
    d.estimated_delivery_timestamp::DATE - d.purchase_timestamp::DATE AS promised_delivery_days,
    i.item_count,
    i.item_value_brl,
    i.freight_brl,
    i.seller_count,
    d.actual_delivery_timestamp::DATE AS actual_delivery_date,
    d.estimated_delivery_timestamp::DATE AS estimated_delivery_date,
    (d.actual_delivery_timestamp::DATE > d.estimated_delivery_timestamp::DATE)::INTEGER AS delivered_late,
    i.primary_seller,
    c.customer_zip_code_prefix AS customer_postcode,
    s.seller_state,
    s.seller_zip_code_prefix AS seller_postcode,
    p.product_category_name AS product_category,
    TRY_CAST(p.product_weight_g AS DOUBLE) AS product_weight_g,
    TRY_CAST(p.product_length_cm AS DOUBLE)
        * TRY_CAST(p.product_width_cm AS DOUBLE)
        * TRY_CAST(p.product_height_cm AS DOUBLE) AS product_volume_cm3
FROM delivered_orders AS d
JOIN customers AS c ON d.customer_id = c.customer_id
JOIN item_totals AS i ON d.order_id = i.order_id
LEFT JOIN sellers AS s ON i.primary_seller = s.seller_id
LEFT JOIN products AS p ON i.primary_product = p.product_id
WHERE d.actual_delivery_timestamp >= d.purchase_timestamp
  AND d.estimated_delivery_timestamp::DATE >= d.purchase_timestamp::DATE
  AND NULLIF(TRIM(c.customer_state), '') IS NOT NULL
ORDER BY d.purchase_timestamp, d.order_id
