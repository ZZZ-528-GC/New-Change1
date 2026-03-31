-- 创建一个用户表，直接复制运行即可
CREATE TABLE IF NOT EXISTS users (
    id INT PRIMARY KEY AUTO_INCREMENT COMMENT '主键ID',
    username VARCHAR(50) NOT NULL COMMENT '用户名',
    email VARCHAR(100) UNIQUE COMMENT '邮箱',
    age TINYINT COMMENT '年龄',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间'
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT '用户信息表';
INSERT INTO users (username, email, age)
VALUES 
('张三', 'zhangsan@test.com', 18),
('李四', 'lisi@test.com', 22),
('王五', 'wangwu@test.com', 25);