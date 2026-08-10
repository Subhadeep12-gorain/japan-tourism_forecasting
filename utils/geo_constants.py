"""Static geographic and hub-spillover data for Japan's 47 prefectures."""

import math

# Hub mapping — each satellite prefecture's nearest tourism hub
hub_map = {
    # Tokyo hub (Kanto)
    "Ibaraki": "Tokyo", "Saitama": "Tokyo", "Chiba": "Tokyo",
    "Tochigi": "Tokyo", "Gunma": "Tokyo", "Kanagawa": "Tokyo", "Yamanashi": "Tokyo",
    # Osaka hub (Kansai)
    "Kyoto": "Osaka", "Nara": "Osaka", "Hyogo": "Osaka",
    "Shiga": "Osaka", "Wakayama": "Osaka", "Mie": "Osaka",
    # Fukuoka hub (Kyushu)
    "Saga": "Fukuoka", "Nagasaki": "Fukuoka", "Kumamoto": "Fukuoka",
    "Oita": "Fukuoka", "Miyazaki": "Fukuoka", "Kagoshima": "Fukuoka",
    # Hiroshima hub (Chugoku)
    "Okayama": "Hiroshima", "Tottori": "Hiroshima",
    "Shimane": "Hiroshima", "Yamaguchi": "Hiroshima",
}

# Per-prefecture geographic attributes
prefecture_geo = {
    "Hokkaido":  {"lat": 43.06, "lon": 141.35, "coastal": 1, "snow_region": 1, "intl_airport": 1},
    "Aomori":    {"lat": 40.82, "lon": 140.74, "coastal": 1, "snow_region": 1, "intl_airport": 0},
    "Iwate":     {"lat": 39.70, "lon": 141.13, "coastal": 1, "snow_region": 1, "intl_airport": 0},
    "Miyagi":    {"lat": 38.27, "lon": 140.87, "coastal": 1, "snow_region": 0, "intl_airport": 0},
    "Akita":     {"lat": 39.72, "lon": 140.10, "coastal": 1, "snow_region": 1, "intl_airport": 0},
    "Yamagata":  {"lat": 38.24, "lon": 140.36, "coastal": 1, "snow_region": 1, "intl_airport": 0},
    "Fukushima": {"lat": 37.75, "lon": 140.47, "coastal": 1, "snow_region": 0, "intl_airport": 0},
    "Ibaraki":   {"lat": 36.34, "lon": 140.45, "coastal": 1, "snow_region": 0, "intl_airport": 0},
    "Tochigi":   {"lat": 36.57, "lon": 139.88, "coastal": 0, "snow_region": 0, "intl_airport": 0},
    "Gunma":     {"lat": 36.39, "lon": 139.06, "coastal": 0, "snow_region": 1, "intl_airport": 0},
    "Saitama":   {"lat": 35.86, "lon": 139.65, "coastal": 0, "snow_region": 0, "intl_airport": 0},
    "Chiba":     {"lat": 35.61, "lon": 140.12, "coastal": 1, "snow_region": 0, "intl_airport": 1},
    "Tokyo":     {"lat": 35.68, "lon": 139.69, "coastal": 1, "snow_region": 0, "intl_airport": 1},
    "Kanagawa":  {"lat": 35.45, "lon": 139.64, "coastal": 1, "snow_region": 0, "intl_airport": 1},
    "Niigata":   {"lat": 37.90, "lon": 139.02, "coastal": 1, "snow_region": 1, "intl_airport": 0},
    "Toyama":    {"lat": 36.70, "lon": 137.21, "coastal": 1, "snow_region": 1, "intl_airport": 0},
    "Ishikawa":  {"lat": 36.59, "lon": 136.63, "coastal": 1, "snow_region": 1, "intl_airport": 0},
    "Fukui":     {"lat": 36.07, "lon": 136.22, "coastal": 1, "snow_region": 1, "intl_airport": 0},
    "Yamanashi": {"lat": 35.66, "lon": 138.57, "coastal": 0, "snow_region": 0, "intl_airport": 0},
    "Nagano":    {"lat": 36.65, "lon": 138.18, "coastal": 0, "snow_region": 1, "intl_airport": 0},
    "Gifu":      {"lat": 35.39, "lon": 136.72, "coastal": 0, "snow_region": 1, "intl_airport": 0},
    "Shizuoka":  {"lat": 34.98, "lon": 138.38, "coastal": 1, "snow_region": 0, "intl_airport": 0},
    "Aichi":     {"lat": 35.18, "lon": 136.91, "coastal": 1, "snow_region": 0, "intl_airport": 1},
    "Mie":       {"lat": 34.73, "lon": 136.51, "coastal": 1, "snow_region": 0, "intl_airport": 0},
    "Shiga":     {"lat": 35.00, "lon": 135.87, "coastal": 0, "snow_region": 0, "intl_airport": 0},
    "Kyoto":     {"lat": 35.02, "lon": 135.76, "coastal": 0, "snow_region": 0, "intl_airport": 0},
    "Osaka":     {"lat": 34.69, "lon": 135.50, "coastal": 1, "snow_region": 0, "intl_airport": 1},
    "Hyogo":     {"lat": 34.69, "lon": 135.18, "coastal": 1, "snow_region": 0, "intl_airport": 1},
    "Nara":      {"lat": 34.68, "lon": 135.83, "coastal": 0, "snow_region": 0, "intl_airport": 0},
    "Wakayama":  {"lat": 34.23, "lon": 135.17, "coastal": 1, "snow_region": 0, "intl_airport": 0},
    "Tottori":   {"lat": 35.50, "lon": 134.24, "coastal": 1, "snow_region": 1, "intl_airport": 0},
    "Shimane":   {"lat": 35.47, "lon": 133.05, "coastal": 1, "snow_region": 1, "intl_airport": 0},
    "Okayama":   {"lat": 34.66, "lon": 133.93, "coastal": 1, "snow_region": 0, "intl_airport": 0},
    "Hiroshima": {"lat": 34.40, "lon": 132.46, "coastal": 1, "snow_region": 0, "intl_airport": 1},
    "Yamaguchi": {"lat": 34.19, "lon": 131.47, "coastal": 1, "snow_region": 0, "intl_airport": 0},
    "Tokushima": {"lat": 34.07, "lon": 134.56, "coastal": 1, "snow_region": 0, "intl_airport": 0},
    "Kagawa":    {"lat": 34.34, "lon": 134.04, "coastal": 1, "snow_region": 0, "intl_airport": 0},
    "Ehime":     {"lat": 33.84, "lon": 132.77, "coastal": 1, "snow_region": 0, "intl_airport": 0},
    "Kochi":     {"lat": 33.56, "lon": 133.53, "coastal": 1, "snow_region": 0, "intl_airport": 0},
    "Fukuoka":   {"lat": 33.61, "lon": 130.42, "coastal": 1, "snow_region": 0, "intl_airport": 1},
    "Saga":      {"lat": 33.25, "lon": 130.30, "coastal": 1, "snow_region": 0, "intl_airport": 0},
    "Nagasaki":  {"lat": 32.74, "lon": 129.87, "coastal": 1, "snow_region": 0, "intl_airport": 0},
    "Kumamoto":  {"lat": 32.79, "lon": 130.74, "coastal": 1, "snow_region": 0, "intl_airport": 0},
    "Oita":      {"lat": 33.24, "lon": 131.61, "coastal": 1, "snow_region": 0, "intl_airport": 0},
    "Miyazaki":  {"lat": 31.91, "lon": 131.42, "coastal": 1, "snow_region": 0, "intl_airport": 0},
    "Kagoshima": {"lat": 31.56, "lon": 130.56, "coastal": 1, "snow_region": 0, "intl_airport": 1},
    "Okinawa":   {"lat": 26.21, "lon": 127.68, "coastal": 1, "snow_region": 0, "intl_airport": 1},
}


def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between two lat/lon points."""
    R = 6371
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


TOKYO_LAT, TOKYO_LON = 35.68, 139.69
OSAKA_LAT, OSAKA_LON = 34.69, 135.50
