from data.tien_xu_ly import load_raw_data

# Doc du lieu goc
df = load_raw_data()

# Loc benh nhan co nhan 4
benh_muc_4 = df[df["num"] == 4]

print("So mau co nhan 4:", len(benh_muc_4))

print("\nThong tin benh nhan dau tien:")
print(benh_muc_4.iloc[0].to_string())